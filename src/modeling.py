"""Leakage-aware model training and evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data import TARGET

RANDOM_STATE = 42

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

def evaluate_models(frame: pd.DataFrame, output_dir: str | Path) -> dict:
    """Select by training CV, then evaluate once on an untouched test set."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y = frame.drop(columns=[TARGET]), frame[TARGET]
    if TARGET in X.columns:
        raise AssertionError("Target leakage detected in predictors.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    candidates = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipelines, comparison = {}, {}
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocess", build_preprocessor(X_train)),
            ("model", estimator),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        pipelines[name] = pipe
        comparison[name] = {
            "cv_r2_mean": float(scores.mean()),
            "cv_r2_std": float(scores.std()),
        }
    selected_name = max(comparison, key=lambda k: comparison[k]["cv_r2_mean"])
    selected = pipelines[selected_name].fit(X_train, y_train)
    predicted = selected.predict(X_test)
    metrics = {
        "selected_model": selected_name,
        "test_set_size": int(len(y_test)),
        "test_r2": float(r2_score(y_test, predicted)),
        "test_mae": float(mean_absolute_error(y_test, predicted)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
        "cross_validation": comparison,
        "random_state": RANDOM_STATE,
        "target": TARGET,
        "predictor_count": int(X.shape[1]),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    perm = permutation_importance(
        selected, X_test, y_test, n_repeats=20,
        random_state=RANDOM_STATE, scoring="r2"
    )
    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(output_dir / "permutation_importance.csv", index=False)
    pd.DataFrame({
        "actual_exam_score": y_test.to_numpy(),
        "predicted_exam_score": predicted,
    }, index=y_test.index).to_csv(output_dir / "holdout_predictions.csv", index_label="row_index")
    return {"metrics": metrics, "importance": importance,
            "actual": y_test, "predicted": predicted}
