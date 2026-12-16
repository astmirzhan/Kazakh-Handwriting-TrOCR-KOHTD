"""Fine-tune TrOCR for the given tokenizer variants and seeds (default: all from the config).

    python scripts/train_trocr.py --config configs/runpod.yaml
    python scripts/train_trocr.py --config configs/runpod.yaml --variants C --seeds 44
    python scripts/train_trocr.py --config configs/runpod.yaml --pilot      # time one epoch, not for the paper

Finished runs are skipped and interrupted runs continue from their last epoch, so the same command
can simply be started again. --stop-after-hours ends the script cleanly before a time limit
(Kaggle stops a session after 12 hours).
"""

import argparse
import time
from pathlib import Path

import torch

from kohtd import trocr
from kohtd.data import load_split
from kohtd.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--variants", nargs="+", help="subset of A B C")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--stop-after-hours", type=float,
                        help="finish the current epoch and stop once this many hours have passed")
    parser.add_argument("--pilot", action="store_true",
                        help="one variant (C), one seed, one epoch, written to <output_dir>/pilot: "
                             "shows the time per epoch and for evaluation")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = Path(config["output_dir"])
    splits = load_split(output_dir, config["data"]["data_dir"])
    deadline = time.time() + 3600 * args.stop_after_hours if args.stop_after_hours else None

    variants = args.variants or config["trocr"]["variants"]
    seeds = args.seeds or config["seeds"]
    runs_dir = output_dir / "runs"
    if args.pilot:
        config["trocr"].update(max_epochs=1, resume=False)
        variants, seeds, runs_dir = variants[-1:], seeds[:1], output_dir / "pilot"

    for variant in variants:
        for seed in seeds:
            if deadline is not None and time.time() > deadline:
                print("Time limit reached; the remaining runs start next time.")
                return
            metrics = trocr.train(config, splits, variant, seed, runs_dir / f"trocr_{variant}_seed{seed}", deadline)
            torch.cuda.empty_cache()
            if args.pilot and metrics:
                print(f"\nPilot on {metrics['gpu']} ({metrics['precision']}): one epoch took "
                      f"{metrics['train_minutes']} min, beam search on validation + test decoding took "
                      f"{metrics['eval_minutes']} min.\nOne full run takes about "
                      f"epochs x {metrics['train_minutes']} + {metrics['eval_minutes']} min "
                      f"(usually 6 to 12 epochs with early stopping).")


if __name__ == "__main__":
    main()
