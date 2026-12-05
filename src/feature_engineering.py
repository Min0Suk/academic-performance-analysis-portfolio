"""Create transparent predictors without using the outcome variable."""
import pandas as pd
from .data_preprocessing import TARGET

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    required = {"study_hours_per_day", "social_media_hours", "netflix_hours"}
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(f"Missing feature-engineering inputs: {sorted(missing)}")
    result["total_screen_time_hours"] = result["social_media_hours"] + result["netflix_hours"]
    screen = result["total_screen_time_hours"].where(result["total_screen_time_hours"] > 0)
    result["study_to_screen_time_ratio"] = result["study_hours_per_day"] / screen
    if TARGET not in result.columns:
        raise ValueError(f"Expected target column '{TARGET}' is missing.")
    return result
