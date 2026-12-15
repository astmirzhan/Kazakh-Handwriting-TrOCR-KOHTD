"""Summarize all finished runs: results tables, model comparison and the analyses for the paper.

    python scripts/analyze.py --config configs/default.yaml

Writes to <output_dir>/results/:
  runs.csv                 one row per run (model, seed, CER, WER, best epoch, minutes per epoch, GPU, ...)
  results_mean_std.csv     mean and standard deviation over seeds per model
  aggregate_ci.json        CER and WER per model pooled over seeds, with document-level bootstrap 95% CIs
  model_comparison.json    paired document-level bootstrap against the reference model
  hardware.json            GPU types used and total GPU hours (all runs should use one GPU type)
  added_tokens.csv/.json   characters added as tokens in variants B and C, and their train/test counts
  letter_analysis.csv      per run: Kazakh-specific vs shared letters, excluded letters, ICC and
                           design effect, seen vs unseen CER matched on length and punctuation
Each run's own analysis (per-letter table, regressions, punctuation breakdown) is in
<output_dir>/runs/<run>/analysis/.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from kohtd.analysis import (added_token_coverage, aggregate_ci, analyze_run, compare_models,
                            hardware_check, results_table)
from kohtd.data import load_split
from kohtd.utils import load_config


def flatten(summary: dict) -> dict:
    """The scalar numbers of a run's analysis summary, for one row of letter_analysis.csv."""
    row = {k: v for k, v in summary.items() if not isinstance(v, (dict, list))}
    row["kazakh_odds_ratio"] = (summary["kazakh_odds_ratio"] or [None])[0]
    row["letters_excluded"] = " ".join(summary["letters_excluded"])
    for key in ("letter_error_clustering", "seen_unseen_matched"):
        row.update({f"{key}_{k}": v for k, v in summary[key].items() if not isinstance(v, list)})
    row["seen_unseen_matched_difference_ci95"] = summary["seen_unseen_matched"].get("difference_ci95")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--reference", default="trocr_C", help="model the others are compared with")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = Path(config["output_dir"])
    runs_dir = output_dir / "runs"
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    n_boot = config["analysis"]["bootstrap"]

    def save_json(name: str, value: dict) -> None:
        (results_dir / name).write_text(json.dumps(value, indent=2, ensure_ascii=False))

    runs, summary = results_table(runs_dir)
    runs.to_csv(results_dir / "runs.csv", index=False)
    summary.to_csv(results_dir / "results_mean_std.csv")
    print("Test results, mean and std over seeds:\n", summary.to_string(), "\n")

    hardware = hardware_check(runs)
    save_json("hardware.json", hardware)
    if not hardware["same_gpu_for_all_runs"]:
        print(f"WARNING: runs used different GPU types {hardware['gpu_types']}; "
              "seed-to-seed differences then include hardware effects.\n")

    pooled = aggregate_ci(runs_dir, n_boot)
    save_json("aggregate_ci.json", pooled)
    print("CER and WER pooled over seeds (95% CI):\n", json.dumps(pooled, indent=2), "\n")

    comparison = compare_models(runs_dir, args.reference, n_boot)
    save_json("model_comparison.json", comparison)
    print("CER difference to", args.reference, "(points, 95% CI):\n", json.dumps(comparison, indent=2), "\n")

    splits = load_split(output_dir)
    train_labels = splits["train"]["label"].tolist()
    tokens, tokens_summary = added_token_coverage(train_labels, splits["test"]["label"].tolist())
    tokens.to_csv(results_dir / "added_tokens.csv", index=False)
    save_json("added_tokens.json", tokens_summary)
    print("Added tokens:\n", json.dumps(tokens_summary, indent=2, ensure_ascii=False), "\n")

    rows = []
    for metrics_file in sorted(runs_dir.glob("*/metrics.json")):
        run = json.loads(metrics_file.read_text())
        letters = analyze_run(metrics_file.parent, train_labels, config["analysis"]["min_letter_count"], n_boot)
        rows.append({"model": run["model"], "seed": run["seed"], **flatten(letters)})
    letter_summary = pd.DataFrame(rows)
    letter_summary.to_csv(results_dir / "letter_analysis.csv", index=False)
    print("Letter-level analysis per run:\n", letter_summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
