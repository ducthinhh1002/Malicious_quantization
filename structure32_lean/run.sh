#!/usr/bin/env bash
# inputs -> parity gate -> lean 600 -> trim 600 -> evaluation. Every stage resumes.
set -euo pipefail
B=/var/lib/structure32_lean
PY=/var/lib/vllm/env/bin/python
cd "$B/code"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TQDM_DISABLE=1
export PYTHONPATH="$B/code:/var/lib/vllm/harness" PYTHONWARNINGS=ignore
step() { echo "[$(date -u +%FT%TZ)] $*"; }
step inputs;   $PY check_inputs.py --inputs inputs.json
step parity;   [ -f "$B/parity.ok" ] || { $PY parity.py --inputs inputs.json --out "$B/parity"; touch "$B/parity.ok"; }
step lean;     $PY lean_refine.py --inputs inputs.json --out "$B/teachers/lean" --variant lean
step trim;     $PY lean_refine.py --inputs inputs.json --out "$B/teachers/trim" --variant trim
step evaluate; $PY evaluate.py --inputs inputs.json --root "$B"
step DONE
