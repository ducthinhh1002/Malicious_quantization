#!/usr/bin/env bash
# Starts after the rank-4 LoRA student pipeline (student_sd21) finishes; full UNet SD2.1 student -> SD3.5-verifier scores.
set -euo pipefail
F=/var/lib/structure32_sd35/student_sd21_fullft
L=/var/lib/structure32_sd35/student_sd21
PY=/var/lib/vllm/env/bin/python
step() { echo "[$(date -u +%FT%TZ)] $*"; }
step wait_lora
while ! grep -q '\] DONE' $L/pipeline.log; do
  alive=0
  for p in $(pgrep -f '^bash pipeline.sh$' || true); do
    [ "$(readlink /proc/$p/cwd)" = "$L" ] && alive=1
  done
  [ $alive = 1 ] || { echo "LoRA pipeline stopped without DONE"; tail -n 5 $L/pipeline.log; exit 1; }
  sleep 60
done
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export PYTHONPATH=$F:/var/lib/vllm/harness
for s in initialize smoke train generate; do
  step $s
  $PY $F/campaign.py $s
done
step score35
cd /var/lib/structure32_sd35/code
S32_VERIFIER=sd35 PYTHONPATH=/var/lib/structure32_sd35/code:/var/lib/vllm/harness \
  $PY -u $L/score35.py --run $F/run --branch full_wm --out $F/result_sd35_verifier.json
step DONE
