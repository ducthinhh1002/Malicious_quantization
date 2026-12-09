#!/usr/bin/env bash
set -euo pipefail
B=/var/lib/structure32_inference_broyden/diag_sd35_janus
cd "$B"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
/var/lib/vllm/env/bin/python -u diag.py
