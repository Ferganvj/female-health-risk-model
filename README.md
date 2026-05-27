# Female Reproductive Health Risk Modeling Pipeline

A reproducible Python pipeline for analyzing miscarriage risk and menstrual irregularity in women aged 24–32 using NHANES public health data.

## Overview

This project investigates the relationship between hormonal, metabolic, and lifestyle variables — including testosterone, thyroid function, BMI, insulin resistance, and reproductive history — and adverse reproductive outcomes using three NHANES survey cycles (2015–2016, 2017–2020, 2021–2023).

**Prediction targets:**
- Miscarriage risk (binary — `RHQ197`)
- Menstrual irregularity (binary — `RHQ031`)

**Models:** Logistic Regression · Random Forest · XGBoost  
**Interpretability:** SHAP beeswarm, waterfall, and dependence plots  
**Evaluation:** ROC-AUC · PR-AUC · Calibration curves · Brier score

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run notebooks in order:

1. `notebooks/01_data_acquisition.ipynb` — download NHANES XPT files
2. `notebooks/02_eda_and_cohort.ipynb` — EDA and cohort filtering
3. `notebooks/03_feature_engineering.ipynb` — feature cleaning and engineering
4. `notebooks/04_modeling.ipynb` — model training and evaluation
5. `notebooks/05_interpretation.ipynb` — SHAP biomarker analysis

Or run the pipeline programmatically from Python:

```python
from pathlib import Path
import yaml

with open("config.yaml") as f:
    config = yaml.safe_load(f)

from src.data.download import download_all
from src.data.merge import build_merged_dataset
from src.features.clean import clean_cohort
from src.features.engineer import engineer_all_features

download_all(config)
cohort = build_merged_dataset(config, Path("data/processed"))
clean = clean_cohort(cohort, config)
features = engineer_all_features(clean, config)
```

## Project Structure

```
├── config.yaml          # All configuration
├── requirements.txt
├── data/
│   ├── raw/             # Downloaded NHANES XPT files (git-ignored)
│   └── processed/       # Parquet outputs from pipeline stages
├── src/
│   ├── data/            # download, loader, merge
│   ├── features/        # clean, engineer
│   ├── analysis/        # eda, stats
│   └── models/          # train, evaluate, interpret
├── notebooks/           # 01–05 workflow notebooks
├── outputs/
│   ├── figures/         # All plots (PNG)
│   └── models/          # Trained model artifacts (joblib)
└── tests/               # pytest unit tests
```

## Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

## Data Source

National Health and Nutrition Examination Survey (NHANES)  
Centers for Disease Control and Prevention  
https://www.cdc.gov/nchs/nhanes/

## Key Engineered Features

| Feature | Formula | Clinical Meaning |
|---------|---------|-----------------|
| `fsh_lh_ratio` | FSH / LH | PCOS / ovarian reserve marker |
| `free_androgen_index` | (Testosterone / SHBG) × 100 | Androgen excess |
| `homa_ir` | (Glucose × Insulin) / 405 | Insulin resistance |
| `t3_t4_ratio` | Free T3 / Free T4 | Thyroid conversion |
| `metabolic_risk_score` | 0–4 composite (BMI, HOMA-IR, waist, glucose) | Metabolic burden |
