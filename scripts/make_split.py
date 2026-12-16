"""Build the writer-independent train/validation/test split once; every run reuses it.

    python scripts/make_split.py --config configs/default.yaml
"""

import argparse
import json
from pathlib import Path

from kohtd.data import add_doc_ids, build_split, load_records, normalize_label, write_split
from kohtd.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = Path(config["output_dir"])

    if (run_dir / "split" / "train.csv").exists() and not args.force:
        raise SystemExit(f"A split already exists in {run_dir / 'split'}; use --force to rebuild it.")

    df = add_doc_ids(load_records(config["data"]), config["data"]).rename(columns={"label": "label_raw"})
    df["label"] = df["label_raw"].map(normalize_label)  # training and evaluation use normalized labels
    splits = build_split(df, config["split"])
    stats = write_split(splits, run_dir, REPO_ROOT / "splits", Path(config["data"]["data_dir"]), full_df=df)
    print(json.dumps(stats, indent=2))
    print(f"\nSplit fingerprint: {stats['fingerprint']} (must be the same on every machine that trains)")
    print(f"\nSplit saved to {run_dir / 'split'}; file lists for publication in {REPO_ROOT / 'splits'}")


if __name__ == "__main__":
    main()
