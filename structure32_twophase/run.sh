#!/usr/bin/env bash
# parity -> k1 3000 -> k1 training images -> refine 600 -> test evaluation. Every stage resumes.
set -euo pipefail
B=/var/lib/structure32_twophase
PY=/var/lib/vllm/env/bin/python
cd "$B/code"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TQDM_DISABLE=1
export PYTHONPATH="$B/code:/var/lib/vllm/harness" PYTHONWARNINGS=ignore
step() { echo "[$(date -u +%FT%TZ)] $*"; }
step parity;   $PY method.py parity --adapter /var/lib/structure32_lean/inputs/k1
step k1;       $PY method.py k1
step images;   $PY method.py images
step refine;   $PY method.py refine
step evaluate; $PY evaluate.py --root "$B"
step DONE
