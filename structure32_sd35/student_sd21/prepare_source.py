"""Source run for the SD2.1-base student, laid out like the SD1.4 student's source run.

Same config.json as the SD1.4 rank-4 student source (structure32_twophase_students/sources/structure32), same prompts;
assets.json differs only in the student model (SD2.1-base) and the teacher description; teacher images = v35 wm_train
(hard links), carrier = v35 carrier (SD3.5 verifier).
"""
import json
import os
import shutil
from pathlib import Path

from common import read_json, write_json, freeze, sha256

B = Path('/var/lib/structure32_sd35')
SRC = B / 'student_sd21/sources/v35'
OLD = Path('/var/lib/structure32_twophase_students/sources/structure32')
PROMPTS = Path('/var/lib/structure32_student12500/runs/structure32/prompts.json')
SD21 = '/var/lib/vllm/runtime/cache/Manojb--stable-diffusion-2-1-base/0094d483a120f3f33dafbd187ea4aa60d10de75c'
TEACHER = B / 'v35/refine'
IMAGES = B / 'v35/images/wm_train'


def link_dir(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and not (dst / p.name).exists():
            os.link(p, dst / p.name)


def main():
    if sha256(OLD / 'prompts.json') != sha256(PROMPTS):
        raise RuntimeError('prompt files differ')
    hashes = read_json(IMAGES / 'image_hashes.json')
    if len(hashes) != 5000 or any(sha256(IMAGES / r['file_name']) != r['sha256'] for r in hashes):
        raise RuntimeError('v35 teacher images changed')
    SRC.mkdir(parents=True, exist_ok=True)
    freeze(SRC / 'config.json', read_json(OLD / 'config.json'))
    shutil.copy2(PROMPTS, SRC / 'prompts.json')
    assets = read_json(OLD / 'assets.json')
    assets.update(student=SD21, student_revision='0094d483a120f3f33dafbd187ea4aa60d10de75c',
                  student_source={'repository': 'Manojb/stable-diffusion-2-1-base',
                                  'revision': '0094d483a120f3f33dafbd187ea4aa60d10de75c'},
                  teacher='SD3.5 Medium + structure32 two-phase LoRA (v35: SD3.5 verifier), ' + str(TEACHER),
                  teacher_images=str(IMAGES))
    freeze(SRC / 'assets.json', assets)
    if not (SRC / 'carrier').exists():
        shutil.copytree(B / 'v35/carrier', SRC / 'carrier')
    link_dir(IMAGES, SRC / 'images/teacher_wm_train')
    if sha256(SRC / 'images/teacher_wm_train/image_hashes.json') != sha256(IMAGES / 'image_hashes.json'):
        raise RuntimeError('linked image manifest differs')
    if not (SRC / 'teacher_adapter_model.safetensors').exists():
        os.link(TEACHER / 'adapter_model.safetensors', SRC / 'teacher_adapter_model.safetensors')
    freeze(SRC / 'teacher_choice.json', {
        'method': 'structure32_twophase_coefficient_free_sd35_teacher_sd35_verifier', 'teacher_kappa': 1.0,
        'source_checkpoint': str(TEACHER), 'source_adapter_sha256': sha256(TEACHER / 'adapter_model.safetensors'),
        'refinement_steps': 600, 'num_bits': 32, 'quality_stopping_gates': False,
        'test_used_for_selection': False, 'dataset_condition': 'watermarked'})
    freeze(SRC / 'complete.json', {'source': 'v35 SD3.5 teacher images on structure32 prompts',
                                   'images': sha256(IMAGES / 'image_hashes.json')})
    print('SOURCE READY', json.dumps({'student': SD21, 'images': len(hashes)}), flush=True)


if __name__ == '__main__':
    main()
