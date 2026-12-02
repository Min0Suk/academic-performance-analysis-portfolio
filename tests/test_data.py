from pathlib import Path
import pandas as pd
from src.data import load_dataset

def test_loader_drops_identifier_and_keeps_target(tmp_path: Path):
    source = tmp_path / "sample.csv"
    pd.DataFrame({
        "student_id": ["S1", "S2"],
        "study_hours_per_day": [2.0, 4.0],
        "exam_score": [60.0, 80.0],
    }).to_csv(source, index=False)
    frame = load_dataset(source)
    assert "student_id" not in frame.columns
    assert "exam_score" in frame.columns
    assert len(frame) == 2
