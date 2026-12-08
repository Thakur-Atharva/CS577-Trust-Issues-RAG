#!/usr/bin/env bash
# Set up the environment with uv and download the datasets.
#   bash setup.sh
# Needs uv and internet access. Creates .venv/ (Python 3.12 and the packages pinned in uv.lock, including
# torch 2.15.0 for CUDA 13), downloads RAMDocs into the Hugging Face cache and NatConfQA into data/raw/,
# and runs the CPU tests.
set -euo pipefail
cd "$(dirname "$0")"

uv sync --frozen
uv run python scripts/download_data.py
uv run python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
uv run pytest -q -m "not gpu"
echo "Setup done. Next: see README.md (the smoke test, then the full reproduction)."
