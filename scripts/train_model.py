"""Train and evaluate the ticket-category model, then save it to artifacts/.

Run from the project root:  python scripts/train_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from supportiq import config  # noqa: E402
from supportiq.models import train  # noqa: E402


def main() -> None:
    df = pd.read_csv(config.SAMPLE_TICKETS_CSV, dtype=str, keep_default_na=False)
    eval_df = (pd.read_csv(train.EVAL_SET_PATH, dtype=str, keep_default_na=False)
               if train.EVAL_SET_PATH.exists() else None)
    print(f"Training on {len(df):,} tickets … (cross-validating 6 candidate models)")
    model, metrics = train.train_and_evaluate(df, eval_df)
    train.save(model, metrics)

    print("\nCross-validation (training data only):")
    for r in metrics["cv_comparison"]:
        print(f"  {r['cv_macro_f1_mean']:.3f} ± {r['cv_macro_f1_std']:.3f}  {r['model']}  "
              f"({r['seconds']} s)")
    t = metrics["test"]
    print(f"\nChosen: {metrics['model_name']}")
    print(f"Held-out TEST set ({t['n']} rows): accuracy {t['accuracy']:.3f}, "
          f"macro-F1 {t['macro_f1']:.3f}")
    print(t["report_text"])
    if "handwritten_check" in metrics:
        h = metrics["handwritten_check"]
        print(f"Hand-written realistic tickets ({h['n']} rows): accuracy {h['accuracy']:.3f}, "
              f"macro-F1 {h['macro_f1']:.3f}")
        print(h["report_text"])
    print(f"Saved model to {train.MODEL_PATH.relative_to(config.PROJECT_ROOT)} "
          f"({metrics['model_file_kb']} KB); total time {metrics['total_seconds']} s")


if __name__ == "__main__":
    main()
