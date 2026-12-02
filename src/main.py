"""Command-line entry point."""
from pathlib import Path
import argparse
import json
from .data import load_dataset
from .eda import generate_eda_outputs
from .modeling import evaluate_models
from .visualization import save_evaluation_plots

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze student habits and exam performance.")
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/student_habits_performance.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    frame = load_dataset(args.data)
    generate_eda_outputs(frame, args.output)
    result = evaluate_models(frame, args.output)
    save_evaluation_plots(result["actual"], result["predicted"],
                          result["importance"], args.output / "figures")
    print(json.dumps(result["metrics"], indent=2))

if __name__ == "__main__":
    main()
