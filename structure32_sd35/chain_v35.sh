#!/usr/bin/env bash
# SD3.5-verifier pipeline on GPU0:
# reader check -> clean calibration images -> carrier -> threshold/T -> smoke -> k1 -> k1 images -> refine
# -> test images -> evaluate -> train images
B=/var/lib/structure32_sd35
export S32_VERIFIER=sd35 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec bash "$B/code/run.sh" reader_check clean_cal carrier35 calib35 smoke k1 images refine final_test evaluate final_train
