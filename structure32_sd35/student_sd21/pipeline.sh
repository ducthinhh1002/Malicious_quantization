#!/usr/bin/env bash
# SD3.5 teacher (v35) images -> SD2.1-base rank-4 student, same campaign as the SD1.4 rank-4 student -> SD3.5-verifier scores.
set -euo pipefail
B=/var/lib/structure32_sd35/student_sd21
Q=$B/student12500/runs/sd35v35_sd21_rank4_student12500_seed0
PY=/var/lib/vllm/env/bin/python
step() { echo "[$(date -u +%FT%TZ)] $*"; }
step prepare_source
(cd /var/lib/structure32_sd35/code && PYTHONPATH=/var/lib/structure32_sd35/code:/var/lib/vllm/harness $PY $B/prepare_source.py)
step campaign
if [ ! -f $Q/status.json ] || ! grep -q '"completed"' $Q/status.json; then
  (cd $B && bash run.sh validate_launch.py)
  sleep 30
  while ! grep -q '"completed"\|"failed"' $Q/status.json; do sleep 60; done
  grep -q '"completed"' $Q/status.json || { echo "student campaign failed"; cat $Q/status.json; exit 1; }
fi
step score35
cd /var/lib/structure32_sd35/code
S32_VERIFIER=sd35 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
  PYTHONWARNINGS=ignore PYTHONPATH=/var/lib/structure32_sd35/code:/var/lib/vllm/harness $PY -u $B/score35.py
step DONE
