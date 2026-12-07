#!/usr/bin/env bash
# Build the student source run: EOT training images + teacher-independent files hard-linked from the twophase source.
set -euo pipefail
T=/var/lib/structure32_twophase_students/sources/structure32
S=/var/lib/structure32_eot_student/sources/structure32_eot_s40
test -f $S/images/teacher_wm_train/image_hashes.json
mkdir -p $S/result $S/scores $S/images
for f in assets.json prompts.json config.json result/threshold.json result/threshold_student.json result/threshold_teacher.json scores/unadapted.json; do
  [ -e $S/$f ] || ln $T/$f $S/$f
done
for d in carrier images/teacher_clean_validation images/teacher_clean_test images/unadapted; do
  [ -e $S/$d ] || cp -al $T/$d $S/$d
done
cat > $S/teacher_choice.json <<J
{"method": "structure32_eot_latent_embedding", "embedding": "attack-aware per-bit hinge (margin 1.0) on the final SD2.1 latent, Adam lr 0.01, 40 steps, channels none/jpeg50/blur2/resize50/noise0.05", "teacher_model": "clean SD2.1 (no fine-tuning)", "num_bits": 32, "quality_stopping_gates": false, "test_used_for_selection": false, "dataset_condition": "watermarked"}
J
echo '{"source": "EOT latent-embedding images (40 steps) on structure32 train prompts and seeds of the twophase teacher images"}' > $S/complete.json
echo SOURCE READY
