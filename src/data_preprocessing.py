"""Load, validate, and save the student habits dataset."""
from pathlib import Path
import pandas as pd

TARGET = "exam_score"
REQUIRED_COLUMNS = {
    "age", "gender", "study_hours_per_day", "social_media_hours",
    "netflix_hours", "part_time_job", "attendance_percentage",
    "sleep_hours", "diet_quality", "exercise_frequency",
    "parental_education_level", "internet_quality",
    "mental_health_rating", "extracurricular_participation", TARGET,
}

def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path, na_values=["None", ""])
    frame = frame.drop(columns=["student_id"], errors="ignore")
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Dataset contains no records.")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    if frame[TARGET].isna().any():
        raise ValueError("Target contains missing or non-numeric values.")
    if not frame[TARGET].between(0, 100).all():
        raise ValueError("Exam scores must be between 0 and 100.")
    return frame

def save_processed_data(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
