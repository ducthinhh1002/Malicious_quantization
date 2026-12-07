#!/usr/bin/env bash
# Constrained Structure32 teacher, level 2: carrier(V) -> k1 3000 -> refine 600 -> evaluation.
# Every stage is resumable/idempotent. Usage:
#   bash run.sh smoke     # 2 k1 steps + 1 refine step on a temporary carrier-free check (needs carrier)
#   bash run.sh all       # full pipeline
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN="${CV2_RUN:-/var/lib/constrained_teacher_v2/run_b}"
# Re-use the view-stable carrier already fitted in the first run (identical config).
CARRIER_FROM="${CV2_CARRIER_FROM:-/var/lib/constrained_teacher_v2/run/carrier}"
PY="${CV2_PYTHON:-/var/lib/vllm/env/bin/python}"
export CUDA_VISIBLE_DEVICES="${CV2_GPU:-0}"
export PYTHONPATH="$HERE:/var/lib/vllm/harness"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TQDM_DISABLE=1 HF_HUB_OFFLINE=1
cd "$HERE"
step() { echo "[$(date -u +%FT%TZ)] $*"; }
copy_carrier() {
  if [ ! -e "$RUN/carrier/complete.json" ] && [ -e "$CARRIER_FROM/complete.json" ]; then
    mkdir -p "$RUN"; cp -a "$CARRIER_FROM" "$RUN/carrier"; echo "carrier copied from $CARRIER_FROM"
  fi
}
case "${1:-all}" in
  smoke)
    $PY prepare_carrier.py --run "$RUN" --stage prepare
    copy_carrier; $PY prepare_carrier.py --run "$RUN" --stage carrier
    $PY k1.py --run "$RUN" --smoke
    $PY refine.py --run "$RUN" --smoke ;;
  all)
    step prepare; $PY prepare_carrier.py --run "$RUN" --stage prepare
    step carrier; copy_carrier; $PY prepare_carrier.py --run "$RUN" --stage carrier
    step k1;      $PY k1.py --run "$RUN"
    step refine;  $PY refine.py --run "$RUN"
    step eval;    $PY evaluate.py --run "$RUN" --stage all
    step DONE ;;
  *) echo "unknown mode"; exit 2 ;;
esac
