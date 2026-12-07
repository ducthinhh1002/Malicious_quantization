#!/usr/bin/env bash
# usage: bash run.sh <stage> [<stage> ...]   every stage resumes
set -euo pipefail
B=/var/lib/structure32_inference
PY=/var/lib/vllm/env/bin/python
cd "$B/code"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TQDM_DISABLE=1
export PYTHONPATH="$B/code:/var/lib/vllm/harness" PYTHONWARNINGS=ignore
for s in "$@"; do
  echo "[$(date -u +%FT%TZ)] $s"
  $PY -u method.py $s
done
echo "[$(date -u +%FT%TZ)] DONE"
