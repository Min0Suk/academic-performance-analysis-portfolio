from pathlib import Path
import pandas as pd
import pytest
from src.data_preprocessing import load_dataset
from src.feature_engineering import engineer_features

def sample_data():
    return pd.DataFrame({
        "student_id": ["A1", "A2"], "age": [20, 21], "gender": ["Female", "Male"],
        "study_hours_per_day": [2.0, 4.0], "social_media_hours": [1.0, 0.0],
        "netflix_hours": [1.0, 0.0], "part_time_job": ["No", "Yes"],
        "attendance_percentage": [80.0, 90.0], "sleep_hours": [7.0, 8.0],
        "diet_quality": ["Good", "Fair"], "exercise_frequency": [2, 3],
        "parental_education_level": ["Bachelor", "Master"],
        "internet_quality": ["Good", "Average"], "mental_health_rating": [7, 8],
        "extracurricular_participation": ["Yes", "No"], "exam_score": [70.0, 85.0],
    })

def test_loader_drops_identifier_and_validates_target(tmp_path: Path):
    path = tmp_path / "sample.csv"; sample_data().to_csv(path, index=False)
    result = load_dataset(path)
    assert "student_id" not in result.columns
    assert "exam_score" in result.columns and len(result) == 2

def test_loader_rejects_missing_required_columns(tmp_path: Path):
    path = tmp_path / "invalid.csv"; pd.DataFrame({"exam_score": [70]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)

def test_feature_engineering_handles_zero_screen_time_and_does_not_change_target():
    original = sample_data().drop(columns="student_id")
    result = engineer_features(original)
    assert result.loc[0, "total_screen_time_hours"] == 2.0
    assert result.loc[0, "study_to_screen_time_ratio"] == 1.0
    assert pd.isna(result.loc[1, "study_to_screen_time_ratio"])
    pd.testing.assert_series_equal(result["exam_score"], original["exam_score"])
