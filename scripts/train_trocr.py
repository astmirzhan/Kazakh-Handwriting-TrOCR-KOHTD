"""Fine-tune TrOCR for the given tokenizer variants and seeds (default: all from the config).

    python scripts/train_trocr.py --config configs/default.yaml
    python scripts/train_trocr.py --variants C --seeds 42      # one run, e.g. to check the epoch budget
"""

import argparse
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
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = Path(config["output_dir"])
    splits = load_split(output_dir)

    for variant in args.variants or config["trocr"]["variants"]:
        for seed in args.seeds or config["seeds"]:
            trocr.train(config, splits, variant, seed, output_dir / "runs" / f"trocr_{variant}_seed{seed}")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
