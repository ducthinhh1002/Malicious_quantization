#!/usr/bin/env bash
# After go.sh (sd21_stab_pc8_64_key1: stability carrier, candidates PCs 8..64, key_seed 1): Janus-Pro-1B LoRA r4 (students_pkg, 12500 steps), verification = SD2.1 reader + the RECOMPUTED carrier
# of this run (VERIFIER=cm code path), same settings as the other runs. Null = Janus unadapted, clean = clean SD2.1 COCO test.
# Student distill / test prompts = COCO disjoint split (final_run/prompts.json), not the Structure32 prompts.
set -uo pipefail
R=/var/lib/test/sd21_stab_pc8_64_key1; W=$R/students_janus; PY=/opt/envs/s32/bin/python; OLD=/var/lib/test/sd35_sd21reader_nocycle2/students_janus
step() { echo "[$(date '+%F %T')] $*"; }
step "cho go.sh xong"
while for p in $(pgrep -f "^bash go.sh"); do case "$(readlink /proc/$p/cwd)" in "$R"|"$R"/*) echo $p;; esac; done | grep -q .; do sleep 300; done   # go.sh cd-s into $R/code
grep -q "ALL DONE" $R/run.log || { step "go.sh KHONG xong (khong co ALL DONE) -> dung, khong chay student"; exit 1; }
for d in $R/final_run/images/wm_train $R/final_run/images/wm_test $R/coco_clean_run/images/clean_test; do
  [ -f $d/image_hashes.json ] || { step "thieu $d"; exit 1; }; done
set -e
step "chuan bi data student"
mkdir -p $W/data/assets $W/models $W/deps
[ -e $W/models/janus_pro_1b ] || cp -al $OLD/models/janus_pro_1b $W/models/
[ -e $W/deps/Janus ] || { cp -al $OLD/deps/Janus $W/deps/; cp -a $OLD/deps/janus_source.json $W/deps/; }
cd $W/data
[ -e train ] || ln -s $R/final_run/images/wm_train train
[ -e test_wm ] || ln -s $R/final_run/images/wm_test test_wm
[ -e test_clean ] || ln -s $R/coco_clean_run/images/clean_test test_clean
PYTHONPATH=/var/lib/test/vllm/harness $PY -u $R/build_cm_assets.py $W/data/assets
echo "{\"source\": \"$R (FRESH SD2.1 two-phase teacher, W image path only, carrier = 32 most VAE-cycle-stable PCs in 8..64, key_seed 1; student data = COCO disjoint split)\"}" > .verified.json
step "Janus LoRA r4"
cd $R/students_pkg && VERIFIER=cm STUDENTS=janus MODES=r4 WORK=$W GPU=${GPU:-0} USE_CURRENT_PYTHON=1 PY_BIN=$PY \
  SD21_SOURCE=$R/source HARNESS=/var/lib/test/vllm/harness bash run.sh
step "STUDENTS ALL DONE"
