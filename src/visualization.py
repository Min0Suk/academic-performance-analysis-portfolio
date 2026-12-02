"""Generate evaluation charts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def save_evaluation_plots(actual, predicted, importance: pd.DataFrame,
                          output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.65)
    low = min(float(actual.min()), float(predicted.min()))
    high = max(float(actual.max()), float(predicted.max()))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set(title="Holdout: Actual vs Predicted Exam Scores",
           xlabel="Actual exam score", ylabel="Predicted exam score")
    fig.tight_layout()
    fig.savefig(output_dir / "predicted_vs_actual.png", dpi=160)
    plt.close(fig)
    top = importance.head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set(title="Permutation Importance (Holdout Set)",
           xlabel="Mean decrease in R² after permutation", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(output_dir / "permutation_importance.png", dpi=160)
    plt.close(fig)
