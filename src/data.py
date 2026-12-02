"""Dataset loading and validation."""
from pathlib import Path
import pandas as pd

TARGET = "exam_score"

def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load de-identified records and validate the target column."""
    frame = pd.read_csv(path, na_values=["None", ""])
    frame = frame.drop(columns=["student_id"], errors="ignore")
    if TARGET not in frame.columns:
        raise ValueError(f"Required target column '{TARGET}' is missing.")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if frame[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")
    return frame
