"""Train the lithology model.

    python -m lithology.train --data data/raw --model-dir models/with-tops
    python -m lithology.train --data data/raw --model-dir models/logs-only --logs-only

Data split (no well appears in two sets):
  train      = train.csv, 98 wells
  validation = the 10 open-test wells: early stopping and the smoothing window
  test       = the 10 blind wells, used only by `lithology.evaluate`
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from lithology.data import TARGET, load_open_test, load_train, split_by_well
from lithology.features import CATEGORICAL, LOCATION
from lithology.metrics import summary
from lithology.model import LithologyModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw", help="folder with train.csv and the open-test files")
    parser.add_argument("--model-dir", default="models/with-tops")
    parser.add_argument(
        "--logs-only",
        action="store_true",
        help="ignore GROUP / FORMATION tops and X/Y/Z location: for LAS files that only have curves",
    )
    parser.add_argument(
        "--validation",
        choices=["open", "wells"],
        default="open",
        help="open: the open-test wells; wells: hold out 15%% of the training wells",
    )
    parser.add_argument("--max-rounds", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=60, help="early-stopping rounds")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--class-weight-power", type=float, default=0.0)
    parser.add_argument("--row-step", type=int, default=2, help="use every n-th training row (faster)")
    args = parser.parse_args()

    started = time.time()
    train_df = load_train(args.data)
    if args.validation == "open":
        val_df = load_open_test(args.data)
    else:
        train_df, val_df = split_by_well(train_df)
    print(
        f"Train: {train_df.WELL.nunique()} wells, {len(train_df):,} samples | "
        f"validation: {val_df.WELL.nunique()} wells, {len(val_df):,} samples"
    )

    params = {"learning_rate": args.learning_rate} if args.learning_rate else None
    model = LithologyModel.fit(
        train_df,
        val_df,
        params=params,
        num_boost_round=args.max_rounds,
        early_stopping_rounds=args.patience,
        class_weight_power=args.class_weight_power,
        row_step=args.row_step,
        drop_features=tuple(CATEGORICAL + LOCATION) if args.logs_only else (),
        log_every=100,
    )
    model.metadata["variant"] = "logs-only" if args.logs_only else "with-tops"
    smoothing = model.tune_smoothing(val_df)
    y_val = val_df[TARGET].to_numpy()
    val_metrics = summary(y_val, model.predict(val_df))
    model.metadata["validation"] = {"source": args.validation, **val_metrics}
    model.metadata["train_seconds"] = round(time.time() - started, 1)
    model.save(args.model_dir)

    print(f"\nBest iteration: {model.metadata['best_iteration']} trees per class")
    print(f"Smoothing window (samples) -> validation penalty score: {json.dumps(smoothing)}")
    print(f"Chosen window: {model.smoothing_window}")
    print(f"Validation: {json.dumps(val_metrics)}")
    print(
        f"Majority-class baseline (always Shale): penalty score {summary(y_val, np.full_like(y_val, 2))['penalty_score']}"
    )
    print("\nTop features by gain:")
    print(model.feature_importance(10).to_string(index=False))
    print(f"\nSaved to {args.model_dir}/ in {model.metadata['train_seconds']} s")


if __name__ == "__main__":
    main()
