#!/usr/bin/env bash
# Install the package on a RunPod PyTorch pod (torch is already installed there).
set -euo pipefail
cd "$(dirname "$0")/.."
pip install --upgrade pip
pip install -e .
python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
