#!/usr/bin/env bash
# Run every experiment of the paper in order. Finished runs are skipped, so the script can be
# restarted after an interruption. Usage: bash scripts/run_all.sh [config]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/runpod.yaml}"

# The GPU and precision of each run are saved in its metrics.json. When runs are split between two
# machines (see kaggle/README.md), analyze.py reports the GPU per run and compares time per GPU.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "No GPU found"

python scripts/inspect_data.py --config "$CONFIG"
if [ ! -f "$(python -c "from kohtd.utils import load_config; print(load_config('$CONFIG')['output_dir'])")/split/train.csv" ]; then
  python scripts/make_split.py --config "$CONFIG"
fi
python scripts/train_trocr.py --config "$CONFIG"
python scripts/train_crnn.py --config "$CONFIG"
python scripts/analyze.py --config "$CONFIG"
