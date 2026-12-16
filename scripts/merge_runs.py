"""Copy finished runs from another machine (for example the Kaggle output) into this output folder.

    python scripts/merge_runs.py /workspace/kaggle_output/kohtd_runs --config configs/runpod.yaml

Only finished runs (with metrics.json) are copied, without model weights or resume checkpoints.
A run that already exists here is left as it is. Every copied run must have been trained on the
same split as this machine (same split fingerprint); otherwise nothing is copied.
"""

import argparse
import json
import shutil
from pathlib import Path

from kohtd.data import load_split, split_fingerprint
from kohtd.utils import load_config

SKIP = shutil.ignore_patterns("best", "best.pt", "resume.pt", "*.tmp", "*.safetensors", "*.bin")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the other machine's output folder (contains runs/)")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = Path(config["output_dir"])
    here = split_fingerprint(load_split(output_dir))

    source_runs = args.source / "runs" if (args.source / "runs").is_dir() else args.source
    finished = sorted(p.parent for p in source_runs.glob("*/metrics.json"))
    if not finished:
        raise SystemExit(f"No finished runs (*/metrics.json) in {source_runs}")

    mismatched = [run.name for run in finished
                  if json.loads((run / "metrics.json").read_text()).get("split_fingerprint") != here]
    if mismatched:
        raise SystemExit(f"These runs used another split than this machine ({here}): {mismatched}. "
                         "Nothing was copied.")

    for run in finished:
        target = output_dir / "runs" / run.name
        if target.exists():
            print(f"exists, left as it is: {run.name}")
            continue
        shutil.copytree(run, target, ignore=SKIP)
        print(f"copied: {run.name}")
    unfinished = [p.name for p in source_runs.iterdir() if p.is_dir() and not (p / "metrics.json").exists()]
    if unfinished:
        print(f"not finished there, not copied: {unfinished}")


if __name__ == "__main__":
    main()
