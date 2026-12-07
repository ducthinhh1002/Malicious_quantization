#!/usr/bin/env bash
# usage: bash gen.sh <worker> <n_workers>
set -euo pipefail
B=/var/lib/structure32_eot_student
cd "$B/code"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$B/code:/var/lib/structure32_inference/code:/var/lib/vllm/harness" PYTHONWARNINGS=ignore
/var/lib/vllm/env/bin/python -u gen.py "$@"
