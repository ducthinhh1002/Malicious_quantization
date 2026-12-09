#!/usr/bin/env bash
set -euo pipefail
B=/var/lib/structure32_inference_broyden
cd "$B"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TQDM_DISABLE=1
export PYTHONPATH="$B/code:/var/lib/vllm/harness" PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
/var/lib/vllm/env/bin/python -u code/vq_roundtrip.py
