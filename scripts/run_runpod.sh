#!/usr/bin/env bash
# The RunPod part of the experiments: TrOCR A, B and C for the given seeds, then the CRNN baseline
# for every seed. Finished runs are skipped and interrupted ones continue, so it can be restarted.
#   bash scripts/run_runpod.sh 44     # TrOCR seed 44 (A, B, C) + CRNN
#   bash scripts/run_runpod.sh        # CRNN only (all TrOCR runs were done on Kaggle)
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-configs/runpod.yaml}"
OUTPUT_DIR="$(python -c "from kohtd.utils import load_config; print(load_config('$CONFIG')['output_dir'])")"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "No GPU found"
if [ ! -f "$OUTPUT_DIR/split/train.csv" ]; then
  python scripts/make_split.py --config "$CONFIG"
fi
if [ "$#" -gt 0 ]; then
  python scripts/train_trocr.py --config "$CONFIG" --seeds "$@"
fi
python scripts/train_crnn.py --config "$CONFIG"
