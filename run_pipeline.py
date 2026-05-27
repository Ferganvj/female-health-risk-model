"""
End-to-end pipeline runner.

Usage:
    python3 run_pipeline.py [--skip-download]

Runs all pipeline stages in order:
  1. Download NHANES XPT files
  2. Merge + cohort filter
  3. Clean + feature engineering
  4. Train models
  5. Evaluate models
  6. SHAP interpretation
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("pipeline")


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def stage_download(config: dict, skip: bool = False) -> None:
    from src.data.download import download_all
    if skip:
        logger.info("Stage 1: download skipped")
        return
    logger.info("Stage 1: Downloading NHANES files...")
    summary = download_all(config, overwrite=False)
    ok = (summary["status"].isin(["downloaded", "skipped"])).sum()
    err = summary["status"].str.startswith("error").sum()
    logger.info("Download: %d OK, %d errors", ok, err)
    if err:
        logger.warning("Some files failed — pipeline will continue with available data")
        print(summary[summary["status"].str.startswith("error")][["cycle", "component", "status"]].to_string())


def stage_merge(config: dict, processed_dir: Path) -> pd.DataFrame:
    cohort_path = processed_dir / "cohort.parquet"
    if cohort_path.exists():
        logger.info("Stage 2: Loading cached cohort from %s", cohort_path)
        return pd.read_parquet(cohort_path)

    logger.info("Stage 2: Merging NHANES cycles and filtering cohort...")
    from src.data.merge import build_merged_dataset
    cohort = build_merged_dataset(config, processed_dir)
    logger.info("Cohort: %d participants", len(cohort))
    return cohort


def stage_features(config: dict, processed_dir: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    feat_path = processed_dir / "features.parquet"
    if feat_path.exists():
        logger.info("Stage 3: Loading cached features from %s", feat_path)
        return pd.read_parquet(feat_path)

    logger.info("Stage 3: Cleaning and engineering features...")
    from src.features.clean import clean_cohort
    from src.features.engineer import engineer_all_features
    clean = clean_cohort(cohort, config)
    features = engineer_all_features(clean, config)
    logger.info("Features: %d rows × %d columns", *features.shape)
    return features


def stage_model(config: dict, features: pd.DataFrame, processed_dir: Path, models_dir: Path) -> dict:
    logger.info("Stage 4: Training models...")
    from src.models.train import train_all_models
    import pickle

    # Explicit clinically-curated feature set — avoids noise from 400+ raw NHANES columns
    FEATURE_COLS = [
        # Hormones
        "LBXTST", "LBXSHBG", "LBXFSH", "LBXLUH", "LBXDHE", "LBXAMH", "LBXPG4", "LBXEST",
        # Derived hormone ratios
        "fsh_lh_ratio", "free_androgen_index",
        # Metabolic
        "LBXGLU", "LBXIN", "BMXBMI", "BMXWAIST",
        # Derived metabolic
        "homa_ir", "waist_bmi_ratio", "metabolic_risk_score",
        # Anthropometric category
        "bmi_category",
        # Lifestyle
        "SMQ020", "ALQ130", "PAD680", "SLD012", "DPQ020",
        # Medical comorbidities
        "MCQ160A", "MCQ160B", "MCQ220",
        # Demographic
        "RIDAGEYR", "RIDRETH3", "INDFMPIR", "DMDEDUC2",
        # Reproductive history
        "RHQ010", "menarche_category", "RHQ131", "n_pregnancies", "ever_pregnant",
    ]
    # OHE-eligible nominal categoricals
    CATEGORICAL_COLS = ["RIDRETH3", "DMDEDUC2"]
    # Only keep columns that actually exist in the feature matrix
    feature_cols = [c for c in FEATURE_COLS if c in features.columns]
    logger.info("Using %d features for modeling", len(feature_cols))

    test_sets = {}
    all_models = {}

    for target_cfg in config["targets"].values():
        target_name = target_cfg["name"]
        if target_name not in features.columns:
            logger.warning("Target %s not found — skipping", target_name)
            continue

        n_valid = features[target_name].notna().sum()
        if n_valid < 50:
            logger.warning("Target %s has only %d valid labels — skipping", target_name, n_valid)
            continue

        models, X_test, y_test = train_all_models(
            df=features,
            target_col=target_name,
            feature_cols=feature_cols,
            categorical_cols=CATEGORICAL_COLS,
            config=config,
            save_dir=models_dir,
        )
        all_models[target_name] = {n: s.best_estimator_ for n, s in models.items()}
        test_sets[target_name] = (X_test, y_test)

        logger.info("CV results for %s:", target_name)
        for model_name, search in models.items():
            logger.info("  %s: ROC-AUC = %.4f", model_name, search.best_score_)

    with open(processed_dir / "test_sets.pkl", "wb") as f:
        pickle.dump(test_sets, f)

    return all_models, test_sets


def stage_evaluate(config: dict, all_models: dict, test_sets: dict, figures_dir: Path) -> None:
    logger.info("Stage 5: Evaluating models...")
    from src.models.evaluate import evaluate_all_models

    for target_name, models in all_models.items():
        if target_name not in test_sets:
            continue
        X_test, y_test = test_sets[target_name]
        metrics = evaluate_all_models(
            models=models,
            X_test=X_test,
            y_test=y_test,
            target_name=target_name,
            save_dir=figures_dir,
        )
        logger.info("\n%s metrics:\n%s", target_name,
                    metrics[["roc_auc", "pr_auc", "f1_weighted", "brier_score"]].to_string())


def stage_interpret(config: dict, all_models: dict, test_sets: dict, figures_dir: Path) -> None:
    logger.info("Stage 6: SHAP interpretation...")
    from src.models.interpret import run_full_interpretation

    for target_name, models in all_models.items():
        if target_name not in test_sets:
            continue
        X_test, y_test = test_sets[target_name]
        ranking = run_full_interpretation(
            models=models,
            X_test=X_test,
            y_test=y_test,
            target_name=target_name,
            save_path=figures_dir,
        )
        logger.info("Top 10 biomarkers for %s:\n%s", target_name,
                    ranking.head(10)[["feature", "ensemble_mean"]].to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    config = load_config("config.yaml")
    processed_dir = Path(config["paths"]["data_processed"])
    models_dir = Path(config["paths"]["outputs_models"])
    figures_dir = Path(config["paths"]["outputs_figures"])

    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    stage_download(config, skip=args.skip_download)
    cohort = stage_merge(config, processed_dir)
    features = stage_features(config, processed_dir, cohort)
    all_models, test_sets = stage_model(config, features, processed_dir, models_dir)
    stage_evaluate(config, all_models, test_sets, figures_dir)
    stage_interpret(config, all_models, test_sets, figures_dir)

    logger.info("Pipeline complete. Figures: %s | Models: %s", figures_dir, models_dir)


if __name__ == "__main__":
    main()
