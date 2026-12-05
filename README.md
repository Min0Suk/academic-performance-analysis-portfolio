# Student Habits & Academic Performance Analysis

An end-to-end analysis of how student lifestyle, study habits, and learning conditions are associated with exam performance. The repository separates exploratory analysis, statistical inference, reusable Python modules, and automated tests.

> **Project context:** This began as a collaborative university course project and has been reorganized for portfolio presentation. Describe the original course work accurately as collaborative rather than claiming sole authorship.

## Research questions
1. What does the dataset reveal about student habits and exam-score distributions?
2. Which observed characteristics are statistically associated with exam scores after controlling for other variables?
3. How accurately can regression models estimate exam scores on held-out synthetic records?

## Project structure
```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_statistical_analysis.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── regression.py
│   └── visualization.py
├── reports/
│   ├── figures/
│   └── final_report.pdf  # generated after results are reviewed
└── tests/
    └── test_preprocessing.py
```

## Dataset
The input contains 1,000 synthetic student records. The public portfolio copy excludes the `student_id` identifier. The outcome is `exam_score`. The dataset was sourced from Kaggle; confirm the original licence and attribution requirements before redistribution outside this repository.

## Workflow
1. **Preprocessing:** load the CSV, remove identifiers, validate required fields and outcome values.
2. **Feature engineering:** derive total screen time and study-to-screen-time ratio. No predictor is calculated using exam_score.
3. **EDA:** inspect distributions, missingness, categorical composition, and relationships with exam scores.
4. **Inference:** estimate multiple linear regression with HC3 heteroskedasticity-robust standard errors. Coefficients are conditional associations, not causal effects.
5. **Prediction:** compare linear regression and random forest using training-set cross-validation; evaluate the selected model once on a held-out test set.
6. **Reporting:** save generated tables and charts under reports/. Create the PDF only after reviewing actual outputs.

## Setup — Windows PowerShell
Python 3.10+ is recommended.
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Run notebooks from the repository root in order:
- `notebooks/01_exploratory_data_analysis.ipynb`
- `notebooks/02_statistical_analysis.ipynb`

Run tests: `pytest`.

## Limitations
- The dataset is synthetic; findings should not be generalized to real students or used for educational decisions.
- Observational associations do not establish causation.
- HC3 standard errors address heteroskedasticity, not all possible model misspecification.
- Holdout performance is an estimate, not a guarantee of future performance.
- Feature importance is not causal impact.
- Redistribution remains subject to the source dataset's licence and attribution terms.

## Tools
Python, pandas, NumPy, scikit-learn, statsmodels, Matplotlib, Seaborn, Jupyter, pytest.
