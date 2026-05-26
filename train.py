\
"""
train.py — Train churn model artifacts (CLI)

Usage:
  python train.py --data path/to/telco_churn.csv --out outputs

Notes:
- Expects a target column named "Churn" by default.
- For classic IBM Telco dataset, Churn is "Yes"/"No"; it will be mapped to 1/0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from joblib import dump

from src.churn_pipeline import train_best_model_from_frame


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to training CSV (must include Churn column).")
    p.add_argument("--out", default="outputs", help="Output directory for artifacts.")
    p.add_argument("--target", default="Churn", help="Target column name (default: Churn).")
    p.add_argument("--test_size", type=float, default=0.13, help="Holdout fraction (default: 0.13).")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument(
        "--tuned",
        action="store_true",
        help="Enable lightweight hyperparameter tuning (slower). Default uses quick baselines.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    pipeline, artifacts, importance_df, top_drivers = train_best_model_from_frame(
        df,
        target_col=args.target,
        test_size=float(args.test_size),
        random_state=int(args.seed),
        quick_mode=not bool(args.tuned),
    )

    dump(pipeline, out_dir / "best_churn_model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(artifacts, indent=2), encoding="utf-8")

    if importance_df is not None and not importance_df.empty:
        importance_df.to_csv(out_dir / "feature_importance.csv", index=False)

    if top_drivers is not None:
        (out_dir / "top_churn_drivers.json").write_text(json.dumps(top_drivers, indent=2), encoding="utf-8")

    print(f"Saved artifacts to: {out_dir.resolve()}")
    print(" - best_churn_model.joblib")
    print(" - metrics.json")
    print(" - feature_importance.csv")
    print(" - top_churn_drivers.json")


if __name__ == "__main__":
    main()
