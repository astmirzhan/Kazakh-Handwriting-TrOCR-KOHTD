#!/usr/bin/env bash
# Run every experiment of the paper in order. Finished runs are skipped, so the script can be
# restarted after an interruption. Usage: bash scripts/run_all.sh [config]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/default.yaml}"

# Run every experiment on the same GPU type, so that differences between seeds and models are not
# mixed with hardware effects. The GPU of each run is saved in its metrics.json, and analyze.py
# warns if the runs used different GPU types.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "No GPU found"

python scripts/inspect_data.py --config "$CONFIG"
if [ ! -f "$(python -c "import yaml,sys; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")/split/train.csv" ]; then
  python scripts/make_split.py --config "$CONFIG"
fi
python scripts/train_trocr.py --config "$CONFIG"
python scripts/train_crnn.py --config "$CONFIG"
python scripts/analyze.py --config "$CONFIG"
