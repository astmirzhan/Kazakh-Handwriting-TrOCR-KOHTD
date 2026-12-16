"""Train the CRNN baseline on the same split for the given seeds (default: all from the config).

    python scripts/train_crnn.py --config configs/runpod.yaml
"""

import argparse
from pathlib import Path

from kohtd import crnn
from kohtd.data import load_split
from kohtd.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = Path(config["output_dir"])
    splits = load_split(output_dir, config["data"]["data_dir"])

    for seed in args.seeds or config["seeds"]:
        crnn.train(config, splits, seed, output_dir / "runs" / f"crnn_seed{seed}")


if __name__ == "__main__":
    main()
