#!/usr/bin/env bash
# wait for the generation worker -> finalize -> source -> SD1.4 r4 campaign (twophase settings). Every stage resumes.
set -euo pipefail
B=/var/lib/structure32_eot_student
GEN_PID=${1:?generation worker bash pid}
step() { echo "[$(date -u +%FT%TZ)] $*"; }
step wait_generation
while kill -0 $GEN_PID 2>/dev/null; do sleep 120; done
step finalize; bash $B/code/gen.sh finalize
step prepare_source; bash $B/prepare_source.sh
step sd14
Q=$B/sd14/student12500/runs/structure32_eot_s40_rank4_student12500_seed0
(cd $B/sd14 && bash run.sh validate_launch.py)
sleep 30
while ! grep -q '"completed"\|"failed"' $Q/status.json; do sleep 120; done
grep -q '"completed"' $Q/status.json || { echo "SD1.4 campaign failed"; cat $Q/status.json; exit 1; }
step DONE
