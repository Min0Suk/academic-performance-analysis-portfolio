"""Inferential and predictive regression workflows."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data_preprocessing import TARGET

RANDOM_STATE = 42
NUMERIC = ["age", "study_hours_per_day", "social_media_hours", "netflix_hours",
           "attendance_percentage", "sleep_hours", "exercise_frequency",
           "mental_health_rating", "total_screen_time_hours",
           "study_to_screen_time_ratio"]
CATEGORICAL = ["gender", "part_time_job", "diet_quality",
               "parental_education_level", "internet_quality",
               "extracurricular_participation"]

def _predictors(frame):
    X = frame.drop(columns=[c for c in [TARGET, "student_id", "study_roi", "productivity_roi"] if c in frame])
    if TARGET in X.columns:
        raise AssertionError("Target leakage detected.")
    return X

def fit_inferential_model(frame):
    """Fit multiple OLS with HC3 robust standard errors."""
    X = _predictors(frame)
    terms = [f'Q("{c}")' for c in NUMERIC if c in X.columns]
    terms += [f'C(Q("{c}"))' for c in CATEGORICAL if c in X.columns]
    if not terms:
        raise ValueError("No recognized predictors available.")
    return smf.ols(f'Q("{TARGET}") ~ ' + " + ".join(terms), data=frame).fit(cov_type="HC3")

def _preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])

def evaluate_predictive_models(frame):
    X, y = _predictors(frame), frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    candidates = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                random_state=RANDOM_STATE, n_jobs=-1),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipelines, rows = {}, []
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocess", _preprocessor(X_train)), ("model", estimator)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        pipelines[name] = pipe
        rows.append({"model": name, "cv_r2_mean": float(scores.mean()),
                     "cv_r2_std": float(scores.std())})
    comparison = pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False)
    selected_name = str(comparison.iloc[0]["model"])
    selected = pipelines[selected_name].fit(X_train, y_train)
    predicted = selected.predict(X_test)
    metrics = {"selected_model": selected_name, "test_size": int(len(y_test)),
               "test_r2": float(r2_score(y_test, predicted)),
               "test_mae": float(mean_absolute_error(y_test, predicted)),
               "test_rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
               "random_state": RANDOM_STATE, "predictor_count": int(X.shape[1])}
    return {"model": selected, "comparison": comparison, "metrics": metrics,
            "actual": y_test, "predicted": predicted}

def run_regression_analysis(frame, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ols = fit_inferential_model(frame)
    prediction = evaluate_predictive_models(frame)
    ci = ols.conf_int()
    coefficients = pd.DataFrame({"term": ols.params.index, "coefficient": ols.params.values,
        "robust_std_error": ols.bse.values, "p_value": ols.pvalues.values,
        "ci_lower": ci[0].values, "ci_upper": ci[1].values})
    coefficients.to_csv(output_dir / "regression_coefficients.csv", index=False)
    prediction["comparison"].to_csv(output_dir / "model_comparison.csv", index=False)
    pd.DataFrame({"actual_exam_score": prediction["actual"].to_numpy(),
                  "predicted_exam_score": prediction["predicted"]},
                 index=prediction["actual"].index).to_csv(
                     output_dir / "holdout_predictions.csv", index_label="row_index")
    (output_dir / "model_metrics.json").write_text(
        json.dumps(prediction["metrics"], indent=2), encoding="utf-8")
    return {"inferential_model": ols, **prediction, "coefficients": coefficients}
