#!/usr/bin/env bash
# TrustMark teacher on SD3.5 Medium, server .21 GPU1: clean images -> parity with .23 -> TrustMark embed -> score.
set -euo pipefail
B=/var/lib/sd35_trustmark
cd "$B"
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
for s in clean parity embed score; do
  echo "[$(date -u +%FT%TZ)] $s"
  /var/lib/vllm/env/bin/python -u code/gen_trustmark.py "$s"
done
echo "[$(date -u +%FT%TZ)] DONE"
