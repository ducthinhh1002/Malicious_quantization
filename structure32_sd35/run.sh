#!/usr/bin/env bash
# usage: run.sh <stage>...   e.g. run.sh clean smoke   |   run.sh k1 images refine final evaluate
# clean: clean SD3.5 train 5000 + test 1000; smoke: sampler parity + 4 mechanics steps; then the two phases;
# final: 5000 watermarked train images (+1000 test) from the refined teacher. Every stage resumes.
set -euo pipefail
B=/var/lib/structure32_sd35
cd "$B/code"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TQDM_DISABLE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$B/code:/var/lib/vllm/harness" PYTHONWARNINGS=ignore
for s in "$@"; do
  echo "[$(date -u +%FT%TZ)] $s"
  /var/lib/vllm/env/bin/python -u method.py "$s"
done
echo "[$(date -u +%FT%TZ)] DONE $*"
