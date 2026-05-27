"""Model training pipeline: preprocessing, SMOTE, CV search, persistence."""

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """
    Impute → scale numerics; impute → OHE categoricals.

    Imputation inside the ColumnTransformer ensures it is fit only on training data
    within each CV fold, preventing target leakage from held-out folds.
    """
    transformers = []
    if numeric_cols:
        num_pipe = SkPipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = SkPipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _make_classifier(model_name: str, config: dict, scale_pos_weight: float = 1.0) -> Any:
    seed = config["project"]["seed"]
    if model_name == "logistic_regression":
        return LogisticRegression(
            solver=config["models"]["logistic_regression"]["solver"],
            max_iter=config["models"]["logistic_regression"]["max_iter"],
            random_state=seed,
        )
    elif model_name == "random_forest":
        return RandomForestClassifier(
            class_weight=config["models"]["random_forest"]["class_weight"],
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        return XGBClassifier(
            eval_metric="logloss",
            use_label_encoder=False,
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(
    model_name: str,
    config: dict,
    preprocessor: ColumnTransformer,
    scale_pos_weight: float = 1.0,
) -> ImbPipeline:
    """
    Build an imblearn Pipeline: [preprocessor → SMOTE → classifier].

    imblearn Pipeline (not sklearn) is required so that SMOTE can be a step
    and is applied only to training folds during CV, preventing data leakage.
    """
    classifier = _make_classifier(model_name, config, scale_pos_weight)
    smote = SMOTE(
        k_neighbors=config["train"]["smote_k_neighbors"],
        random_state=config["project"]["seed"],
    )
    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", smote),
            ("classifier", classifier),
        ]
    )


def get_param_grid(model_name: str, config: dict) -> dict:
    """
    Return a hyperparameter grid from config, prefixed with 'classifier__'
    for Pipeline compatibility.
    """
    raw = config["models"][model_name]
    skip = {"solver", "max_iter", "class_weight", "scale_pos_weight"}
    grid = {
        f"classifier__{k}": v
        for k, v in raw.items()
        if k not in skip and isinstance(v, list)
    }
    return grid


def run_cv_search(
    pipeline: ImbPipeline,
    param_grid: dict,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    scoring: str = "roc_auc",
    n_jobs: int = -1,
    seed: int = 42,
) -> GridSearchCV:
    """Run StratifiedKFold GridSearchCV and return the fitted search object."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        refit=True,
        n_jobs=n_jobs,
        verbose=0,
        return_train_score=False,
    )
    search.fit(X, y)
    logger.info(
        "CV search complete. Best %s = %.4f | params: %s",
        scoring,
        search.best_score_,
        search.best_params_,
    )
    return search


def get_feature_names_out(pipeline: ImbPipeline) -> list[str]:
    """Extract aligned feature names after ColumnTransformer transformation."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:  # noqa: BLE001
        return []


def train_all_models(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    categorical_cols: list[str],
    config: dict,
    save_dir: Path,
) -> tuple[dict[str, GridSearchCV], pd.DataFrame, pd.Series]:
    """
    Full training loop for one target variable.

    For each model (logistic_regression, random_forest, xgboost):
      1. 80/20 stratified train/test split
      2. Build imblearn pipeline (preprocessor → SMOTE → classifier)
      3. GridSearchCV with StratifiedKFold
      4. Save best model to save_dir/{target_col}_{model_name}.joblib

    Returns:
      models dict, X_test, y_test
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    seed = config["project"]["seed"]

    valid_features = [c for c in feature_cols if c in df.columns]
    X = df[valid_features]
    y = df[target_col].dropna()
    X = X.loc[y.index]

    # Class ratio for XGBoost scale_pos_weight
    neg, pos = (y == 0).sum(), (y == 1).sum()
    scale_pos_weight = float(neg / pos) if pos > 0 else 1.0
    logger.info(
        "Target=%s | n=%d | positive=%d (%.1f%%) | scale_pos_weight=%.2f",
        target_col,
        len(y),
        pos,
        100 * pos / len(y),
        scale_pos_weight,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["train"]["test_size"],
        stratify=y,
        random_state=seed,
    )

    numeric_cols = [c for c in valid_features if c not in categorical_cols]
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    models: dict[str, GridSearchCV] = {}
    cv_cfg = config["cv"]

    for model_name in ["logistic_regression", "random_forest", "xgboost"]:
        logger.info("Training %s for target=%s ...", model_name, target_col)
        pipeline = build_pipeline(model_name, config, preprocessor, scale_pos_weight)
        param_grid = get_param_grid(model_name, config)

        search = run_cv_search(
            pipeline,
            param_grid,
            X_train,
            y_train,
            n_splits=cv_cfg["n_splits"],
            scoring=cv_cfg["scoring_primary"],
            n_jobs=cv_cfg["n_jobs"],
            seed=seed,
        )

        model_path = save_dir / f"{target_col}_{model_name}.joblib"
        joblib.dump(search.best_estimator_, model_path)
        logger.info("Saved model: %s", model_path)
        models[model_name] = search

    return models, X_test, y_test
