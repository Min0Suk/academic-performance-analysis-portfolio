# Student Habits & Academic Performance Analysis

A reproducible analysis of how student lifestyle, study habits, and learning conditions are associated with exam performance.

> **Portfolio note:** This is a cleaned and refactored implementation of a collaborative university course project. The historical notebook is retained in `archive/original/` with contributor identifiers and saved cell outputs removed. Use the modular workflow below as the current implementation.

## Research question

Which observed behavioural, lifestyle, and demographic characteristics are associated with exam scores, and how well can a regression model estimate scores on unseen records?

## What this project demonstrates

- Data quality checks and preprocessing
- Exploratory analysis and reproducible visualizations
- Leakage-aware regression modelling with scikit-learn pipelines
- Train/test evaluation and cross-validation
- Model comparison using MAE, RMSE, and R²
- Modular Python structure and automated tests

## Dataset

The dataset contains 1,000 synthetic student records. The portfolio copy removes the `student_id` identifier column. The prediction target is `exam_score`.

The original dataset was sourced from Kaggle. Verify the source dataset's licence and attribution requirements before redistributing it outside this repository.

## Methodology

1. Load the de-identified CSV and validate the target.
2. Split records into training and holdout test sets.
3. Apply preprocessing inside a scikit-learn pipeline: median imputation and scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features.
4. Compare linear regression and random forest using 5-fold cross-validation on training data.
5. Select by mean cross-validation R², refit on the training partition, and evaluate once on the holdout set.
6. Export metrics, permutation importance, and charts under `reports/`.

**Leakage controls:** `exam_score` is excluded from predictors. Derived ratios that use the target (including the former `study_roi` and `productivity_roi`) are not used. Preprocessing is fitted within each training fold.

## Project structure

```text
.
├── archive/original/       # Sanitized historical course notebook
├── data/raw/               # De-identified input CSV
├── notebooks/              # Notebook entry point
├── src/
│   ├── data.py              # Loading and validation
│   ├── eda.py               # Data profile and correlation analysis
│   ├── modeling.py          # Preprocessing, CV, evaluation
│   ├── visualization.py     # Charts
│   └── main.py              # CLI entry point
├── tests/                   # Unit tests
├── reports/figures/         # Generated charts
├── requirements.txt
└── README.md
```

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m src.main
```

Run tests with `pytest`.

## Generated outputs

- `reports/data_profile.json`
- `reports/metrics.json`
- `reports/permutation_importance.csv`
- `reports/holdout_predictions.csv`
- `reports/figures/correlation_matrix.png`
- `reports/figures/predicted_vs_actual.png`
- `reports/figures/permutation_importance.png`

Metrics are generated at runtime; no performance score is claimed in advance.

## Limitations

- The dataset is synthetic; results should not be generalized to real students or used for educational decisions.
- Observational associations do not establish causation.
- A single holdout split and cross-validation provide an initial estimate, not a guarantee of future performance.
- Permutation importance measures model reliance, not causal impact.
- Verify source-data provenance and licence before external redistribution.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, and pytest.
