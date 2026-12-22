#!/usr/bin/env bash
# SD2.1 two-phase teacher, W = image path only, = the sd21_nocycle_fresh run of 2026-12-19 with ONE change (anh Tung,
# 2026-12-22): the key is changed (config key_seed 0 -> 1). Carrier rule unchanged: 32 most VAE-cycle-stable PCs in
# 8..64, so the same 32 PCs as sd21_nocycle_fresh, but a different order and different key signs.
# Threshold (1% FPR on 5000 clean calibration), sigma, T recomputed for this carrier; teacher k1 + refine retrained;
# student data on the COCO disjoint split. Clean SD2.1 images are deterministic (same model/seeds/settings) and are
# hard-linked from sd21_nocycle_fresh; generate_set re-checks their generation settings and every sha256.
set -euo pipefail
R=/var/lib/test/sd21_stab_pc8_64_key1; S0=/var/lib/test/structure32_student12500/runs/structure32; S=$R/source
F=/var/lib/test/sd21_nocycle_fresh     # previous run: clean images (hard links) + printed comparison only
PY=/opt/envs/s32/bin/python; H=/var/lib/test/vllm/harness
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TQDM_DISABLE=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
export PYTHONPATH="$R/code:$H"
step() { echo "[$(date '+%F %T')] $*"; }
if [ ! -f $S/assets.json ]; then
  step "source: ONLY config/prompts/assets from $S0 (model paths -> /var/lib/test/vllm); no carrier, no threshold"
  mkdir -p $S/images; cp -a $S0/prompts.json $S/
  for f in assets.json config.json; do sed 's#/var/lib/vllm/#/var/lib/test/vllm/#g' $S0/$f > $S/$f; done
  cmp $S/prompts.json $F/source/prompts.json && cmp $S/assets.json $F/source/assets.json && cmp $S/config.json $F/source/config.json
  python3 - $S/config.json <<'PYEOF'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); assert c['carrier_pc_min'] == 8 and c['carrier_pc_max'] == 64 and c['stable_candidate_count'] == 32 and c['key_seed'] == 0
c['key_seed'] = 1; json.dump(c, open(p, 'w'), indent=2); print('config: key_seed 0 -> 1 (candidates PCs 8..64 unchanged)')
PYEOF
  for d in teacher_clean_train teacher_clean_calibration clean_test; do cp -al $F/source/images/$d $S/images/; done
  mkdir -p $R/coco_clean_run/images; cp -a $F/coco_clean_run/{assets.json,config.json,prompts.json} $R/coco_clean_run/
  cp -al $F/coco_clean_run/images/clean_test $R/coco_clean_run/images/
fi
[ ! -e $S/carrier/complete.json ] || [ -f $R/.detector_done ] || { step "carrier already present before the detector stage -> stop"; exit 1; }
cd $R/code
step "stage: clean (verify linked clean images: settings + sha256)"; $PY -u method.py clean
if [ ! -f $R/.detector_done ]; then
  python3 -c "import json;c=json.load(open('$S/config.json'));assert c['carrier_pc_min']==8 and c['carrier_pc_max']==64 and c['key_seed']==1, c"
  step "stage: carrier (harness carrier_stage, VAE-cycle stability, PCs 8..64, key_seed 1)"; (cd $H && $PY -u semantic_teacher.py --run $S --stage carrier)
  step "stage: score clean calibration"; (cd $H && $PY -u semantic_teacher.py --run $S --stage score --directories teacher_clean_calibration)
  step "stage: threshold + calibration target"
  $PY -u - "$S" "$F/source" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
from semantic_report import freeze_null
from semantic_threshold import frozen_calibration
S, OLD = Path(sys.argv[1]), Path(sys.argv[2])
t = freeze_null(S, 'teacher'); cal = frozen_calibration(S)
new, old = json.load(open(S / 'carrier/key.json')), json.load(open(OLD / 'carrier/key.json'))
oc = json.load(open(OLD / 'teacher_fp/calibration_target.json'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:8]
print('carrier  new', sha(S / 'carrier/complete.json'), '| sd21_nocycle_fresh (8..64)', sha(OLD / 'carrier/complete.json'))
print('PCs      new', new['selected_pc_indices'], '\n         prev', old['selected_pc_indices'])
print('common PCs', len(set(new['selected_pc_indices']) & set(old['selected_pc_indices'])), '/ 32')
print('tau      new', cal['threshold'], '| prev', oc['threshold'], '  sigma new', cal['sigma_clean'], '| prev', oc['sigma_clean'])
print('T        new', cal['targets'][0]['target_score'], '| prev', oc['targets'][0]['target_score'], '  empirical FPR', t['empirical_fpr'])
PYEOF
  touch $R/.detector_done
fi
step "stage: smoke";  $PY -u method.py k1 --smoke 2
if grep -q W_latent $R/smoke_k1/smoke.jsonl || ! grep -q W_cycle $R/smoke_k1/smoke.jsonl; then step "SMOKE: sai nhanh W -> dung"; exit 1; fi
for s in k1 images refine final evaluate; do step "stage: $s"; $PY -u method.py $s; done
for s in k1 refine; do
  if grep -q W_latent $R/$s/losses.jsonl; then step "$s co W_latent -> SAI"; exit 1; fi
  python3 -c "import json;p=json.load(open('$R/$s/protocol.json'));print('$s protocol w_branches', p['w_branches'], 'carrier', p['carrier'][:8])"
done
step "teacher evaluation:"; cat $R/eval/summary.json
step "ALL DONE"
