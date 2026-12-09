#!/usr/bin/env bash
# SD35_SD21verifier.txt: SD3.5 two-phase teacher with SD2.1 reader/carrier -> 5000+1000 images -> Janus-Pro-1B LoRA r4.
# Everything of this experiment lives in /var/lib/sd35_sd21reader. GPU0 of .21. Every stage resumes.
set -euo pipefail
R=/var/lib/sd35_sd21reader
PY=/var/lib/vllm/env/bin/python
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TQDM_DISABLE=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
step() { echo "[$(date -u +%FT%TZ)] $*"; }
cd $R/code
for s in smoke k1 images refine final_test evaluate final_train; do
  step "teacher stage: $s"
  PYTHONPATH="$R/code:/var/lib/vllm/harness" $PY -u method.py $s
done
step "teacher evaluation:"; cat $R/eval/summary.json
# ---- distillation to Janus-Pro-1B LoRA r4 (existing student package, SD2.1 reader + old carrier for verification)
W=$R/students_janus; mkdir -p $W/data/assets $W/models $W/deps
cd $W/data
[ -e train ] || ln -s $R/images/wm_train train
[ -e test_wm ] || ln -s $R/images/wm_test test_wm
[ -e test_clean ] || ln -s $R/images/clean_test test_clean
cp -n $R/verifier_assets/* assets/
echo "{\"source\": \"$R/images (SD3.5 two-phase teacher, SD2.1 reader)\"}" > .verified.json
cd $W/models; [ -e janus_pro_1b ] || ln -s /var/lib/structure32_janus_ar/model janus_pro_1b
echo '{"repo": "deepseek-ai/Janus-Pro-1B", "revision": "960ab33191f61342a4c60ae74d8dc356a39fafcb"}' > .janus_pro_1b.ready.json
cd $W/deps; [ -e Janus ] || ln -s /var/lib/structure32_janus_ar/Janus Janus; [ -e janus_deps ] || ln -s /var/lib/structure32_janus_ar/deps janus_deps
step "Janus LoRA r4"
cd $R/students_pkg && VERIFIER=cm STUDENTS=janus MODES=r4 WORK=$W GPU=0 USE_CURRENT_PYTHON=1 PY_BIN=$PY bash run.sh
step "ALL DONE"
