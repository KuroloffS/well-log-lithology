"""Score the trained model on the blind test wells and write reports.

    python -m lithology.evaluate --data data/raw --model-dir models/with-tops

Writes to reports/<model name>/: metrics.json, per_class.csv, per_well.csv, confusion_matrix.png and a
well-log plot for the blind well with the median score (a typical well, not the best one).
With --min-score the command exits with an error when the blind score is lower (CI gate).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lithology.data import TARGET, load_blind_test, load_open_test
from lithology.labels import index_to_names
from lithology.metrics import confusion, per_class_report, per_well_scores, summary
from lithology.model import LithologyModel
from lithology.plots import plot_confusion, plot_well

# Final scores of the 13 finalist models on the same 10 blind wells (competition results table).
LEADERBOARD = {"1st place": -0.4690, "5th place": -0.5084, "10th place": -0.5221, "12th place": -0.5263}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--model-dir", default="models/with-tops")
    parser.add_argument("--reports", default=None, help="default: reports/<model folder name>")
    parser.add_argument("--min-score", type=float, default=None, help="fail if the blind penalty score is lower")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    reports = Path(args.reports or Path("reports") / Path(args.model_dir).name)
    reports.mkdir(parents=True, exist_ok=True)
    model = LithologyModel.load(args.model_dir)

    results = {}
    for name, loader in [("validation_open_test", load_open_test), ("blind_test", load_blind_test)]:
        df = loader(args.data)
        y, pred = df[TARGET].to_numpy(), model.predict(df)
        results[name] = {"wells": int(df.WELL.nunique()), **summary(y, pred)}
        if name == "blind_test":
            blind, y_blind, pred_blind = df, y, pred
    results["blind_baseline_always_shale"] = summary(y_blind, np.full_like(y_blind, 2))
    results["competition_blind_scores"] = LEADERBOARD

    per_class = per_class_report(y_blind, pred_blind).round(3)
    per_well = per_well_scores(blind.WELL.to_numpy(), y_blind, pred_blind)
    per_class.to_csv(reports / "per_class.csv", index=False)
    per_well.to_csv(reports / "per_well.csv", index=False)
    (reports / "metrics.json").write_text(json.dumps(results, indent=2))

    print(json.dumps(results, indent=2))
    print("\nBlind test, per lithology:\n" + per_class.to_string(index=False))
    print("\nBlind test, per well (worst first):\n" + per_well.to_string(index=False))

    if not args.no_plots:
        plot_confusion(
            confusion(y_blind, pred_blind), reports / "confusion_matrix.png", "Blind test wells (row-normalised)"
        )
        median_well = per_well.iloc[len(per_well) // 2]["well"]
        well = blind[blind.WELL == median_well].sort_values("DEPTH_MD")
        idx = well.index.to_numpy()
        plot_well(
            well,
            pred_blind[idx],
            truth=y_blind[idx],
            title=f"Blind well {median_well}: accuracy {(pred_blind[idx] == y_blind[idx]).mean():.0%}",
            out=reports / "blind_well_log.png",
        )
        print(f"\nPlots: {reports / 'confusion_matrix.png'}, {reports / 'blind_well_log.png'}")
        top = index_to_names(np.bincount(pred_blind[idx], minlength=12).argsort()[::-1][:3])
        print(f"Most common predicted rocks in {median_well}: {', '.join(top)}")

    score = results["blind_test"]["penalty_score"]
    if args.min_score is not None and score < args.min_score:
        print(f"\nQUALITY GATE FAILED: blind penalty score {score} < {args.min_score}")
        sys.exit(1)
    if args.min_score is not None:
        print(f"\nQuality gate passed: blind penalty score {score} >= {args.min_score}")


if __name__ == "__main__":
    main()
