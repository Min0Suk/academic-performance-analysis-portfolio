"""Create exploratory and regression figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from .data_preprocessing import TARGET

def _out(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def create_eda_figures(frame, output_dir):
    out = _out(output_dir)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=frame, x=TARGET, bins=25, kde=True, ax=ax)
    ax.set(title="Distribution of Exam Scores", xlabel="Exam score", ylabel="Record count")
    fig.tight_layout()
    fig.savefig(out / "exam_score_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.regplot(data=frame, x="study_hours_per_day", y=TARGET, ax=ax,
                scatter_kws={"alpha": 0.45}, line_kws={"color": "crimson"})
    ax.set(title="Study Time and Exam Scores", xlabel="Study hours per day", ylabel="Exam score")
    fig.tight_layout()
    fig.savefig(out / "study_hours_vs_exam_score.png", dpi=180)
    plt.close(fig)

    numeric = frame.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(numeric.corr(), cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlation Matrix of Numeric Variables")
    fig.tight_layout()
    fig.savefig(out / "correlation_matrix.png", dpi=180)
    plt.close(fig)

def create_regression_figures(results, output_dir):
    out = _out(output_dir)
    actual, predicted = results["actual"], results["predicted"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.6)
    low = min(float(actual.min()), float(predicted.min()))
    high = max(float(actual.max()), float(predicted.max()))
    ax.plot([low, high], [low, high], "--", color="black")
    ax.set(title="Holdout: Actual vs Predicted", xlabel="Actual exam score", ylabel="Predicted exam score")
    fig.tight_layout()
    fig.savefig(out / "actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    residuals = actual.to_numpy() - predicted
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(predicted, residuals, alpha=0.6)
    ax.axhline(0, ls="--", color="black")
    ax.set(title="Holdout Residual Plot", xlabel="Predicted exam score", ylabel="Residual")
    fig.tight_layout()
    fig.savefig(out / "residual_plot.png", dpi=180)
    plt.close(fig)

    coef = results["coefficients"]
    coef = coef[coef.term != "Intercept"].copy()
    coef = coef.loc[coef.coefficient.abs().nlargest(12).index].sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(coef.term, coef.coefficient, xerr=1.96 * coef.robust_std_error)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title="Largest OLS Coefficients (Approx. 95% HC3 Intervals)",
           xlabel="Estimated coefficient", ylabel="Model term")
    fig.tight_layout()
    fig.savefig(out / "ols_coefficients.png", dpi=180)
    plt.close(fig)
