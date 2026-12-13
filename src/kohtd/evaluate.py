"""Saving test predictions and metrics for one training run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .metrics import add_error_counts, doc_bootstrap_ci, summarize, summarize_all


def save_test_results(run_dir: Path, model_name: str, seed: int, splits: dict[str, pd.DataFrame],
                      test_preds: list[str], extra: dict, n_boot: int = 2000) -> dict:
    """Write `test_predictions.csv` and `metrics.json` into `run_dir` and return the metrics."""
    train_labels = set(splits["train"]["label"])
    pred_df = add_error_counts(splits["test"].assign(pred=test_preds))
    pred_df["seen_in_train"] = pred_df["label"].isin(train_labels)
    pred_df.to_csv(run_dir / "test_predictions.csv", index=False)

    seen, unseen = pred_df[pred_df["seen_in_train"]], pred_df[~pred_df["seen_in_train"]]
    metrics = {
        "model": model_name,
        "seed": seed,
        **summarize_all(pred_df),
        **doc_bootstrap_ci(pred_df, n_boot=n_boot, seed=seed),
        "cer_seen": round(summarize(seen)["cer"], 3) if len(seen) else None,
        "cer_unseen": round(summarize(unseen)["cer"], 3) if len(unseen) else None,
        "test_images": len(pred_df),
        "test_documents": int(pred_df["doc_id"].nunique()),
        **extra,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics
