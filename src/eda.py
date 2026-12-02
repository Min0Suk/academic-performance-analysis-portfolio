"""Generate compact dataset-quality and exploratory-analysis outputs."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def generate_eda_outputs(frame: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    numeric = frame.select_dtypes(include=["number"])
    summary = {
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "missing_values": {key: int(value) for key, value in frame.isna().sum().items()},
        "numeric_describe": json.loads(numeric.describe().to_json()),
        "categorical_columns": frame.select_dtypes(exclude=["number"]).columns.tolist(),
    }
    (output_dir / "data_profile.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    corr = numeric.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=75, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    ax.set_title("Numeric Feature Correlation Matrix")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(figures / "correlation_matrix.png", dpi=160)
    plt.close(fig)
