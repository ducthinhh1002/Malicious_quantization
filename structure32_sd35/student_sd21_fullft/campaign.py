"""SD3.5 teacher (v35, SD3.5 verifier) images -> full UNet fine-tuning of SD2.1-base.

Same data, prompts, test generation and scoring as the rank-4 LoRA student (student_sd21); only LoRA r4 -> full UNet.
Full-FT settings of the earlier full-FT SD student: all UNet parameters (VAE / text encoder frozen), ordinary denoising
MSE, lr 1e-5 until 7500 then cosine to 2e-6 at 12500 (schedule.py factor), batch 4, BF16, 12500 updates, seed 0,
fixed endpoint (no validation selection). Null for scoring: clean SD3.5 test images (score35.py); no SD2.1-base images.
usage: campaign.py initialize | smoke | train | generate
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HARNESS = Path('/var/lib/vllm/harness')
sys.path[:0] = [str(ROOT), str(HARNESS)]
from common import read_json, write_json, freeze, sha256  # noqa: E402

SOURCE = Path('/var/lib/structure32_sd35/student_sd21/sources/v35')
LORA_RUN = Path('/var/lib/structure32_sd35/student_sd21/student12500/runs/sd35v35_sd21_rank4_student12500_seed0/student12500')
RUN = ROOT / 'run'
BRANCH = 'full_wm'


def link(name, src):
    dst = RUN / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src, target_is_directory=src.is_dir())


def initialize():
    RUN.mkdir(exist_ok=True)
    for name in ('assets.json', 'prompts.json', 'carrier', 'images/teacher_wm_train'):
        link(name, SOURCE / name)
    c = read_json(SOURCE / 'config.json')
    c.update(ranks=[], lora_only=False, paper_full_ema=False, train_clean_controls=False, max_train_steps=12500,
             checkpoint_steps=[], full_learning_rate=1e-5, batch_size=4, precision='bf16')
    freeze(RUN / 'config.json', c)
    rows = read_json(RUN / 'images/teacher_wm_train/image_hashes.json')
    if len(rows) != 5000 or any(sha256(RUN / 'images/teacher_wm_train' / r['file_name']) != r['sha256'] for r in rows):
        raise RuntimeError('teacher images changed')
    freeze(ROOT / 'identity.json', {
        'trainer_sha256': sha256(HARNESS / 'vendor/diffusers/train_text_to_image.py'),
        'assets_sha256': sha256(SOURCE / 'assets.json'), 'data_sha256': sha256(SOURCE / 'images/teacher_wm_train/image_hashes.json'),
        'teacher_adapter_sha256': sha256(SOURCE / 'teacher_adapter_model.safetensors'),
        'code': {p.name: sha256(p) for p in ROOT.glob('*.py')}, 'steps': 12500, 'batch': 4, 'precision': 'bf16',
        'scope': 'all UNet parameters; VAE/text encoder frozen', 'student': read_json(SOURCE / 'assets.json')['student'],
        'loss': 'ordinary diffusion denoising MSE; no watermark-specific objective',
        'lr': '1e-5 until 7500; cosine to 2e-6 at 12500', 'selection': 'fixed 12500'})
    print('INITIALIZED', flush=True)


def command(smoke=False):
    from student import training_command
    c = read_json(RUN / 'config.json'); a = read_json(RUN / 'assets.json')
    if smoke:
        c.update(max_train_steps=4)
    cmd = training_command(c, a, RUN, {'name': BRANCH, 'kind': 'full', 'condition': 'wm'})
    cmd[cmd.index('--checkpointing_steps') + 1] = '1250'
    cmd += ['--checkpoints_total_limit', '2']
    if smoke:
        cmd[cmd.index('--output_dir') + 1] = str(RUN / 'technical_smoke')
    else:
        out = RUN / 'students' / BRANCH
        saved = sorted([p for p in out.glob('checkpoint-*') if (p / 'scheduler.bin').exists()], key=lambda p: int(p.name.split('-')[-1]))
        if saved:
            cmd += ['--resume_from_checkpoint', str(saved[-1])]
    return [sys.executable, str(ROOT / 'driver.py'), '--identity', str(ROOT / 'identity.json'), *cmd[2:]]


def train(smoke=False):
    import torch
    from safetensors.torch import load_file
    from student import checkpoint_hashes
    out = RUN / ('technical_smoke' if smoke else 'students/' + BRANCH)
    if (out / 'complete.json').exists():
        print('TRAINED', out, flush=True)
        return
    subprocess.run(command(smoke), cwd=HARNESS, check=True)
    weights = out / 'unet/diffusion_pytorch_model.safetensors'
    tensors = load_file(str(weights))
    if not all(torch.isfinite(t).all() for t in tensors.values()):
        raise RuntimeError('nonfinite UNet')
    initial = Path(read_json(RUN / 'assets.json')['student']) / 'unet/diffusion_pytorch_model.safetensors'
    if initial.exists():
        base = load_file(str(initial))
        if not any(not torch.equal(v.float(), base[k].float()) for k, v in tensors.items() if k in base):
            raise RuntimeError('UNet did not change')
    rows = (RUN / 'metrics/train_loss.jsonl').read_text().splitlines() if (RUN / 'metrics/train_loss.jsonl').exists() else []
    freeze(out / 'complete.json', {'checkpoints': checkpoint_hashes(out), 'full_unet': True,
                                   'last_logged_step': __import__('json').loads(rows[-1])['step'] if rows else None})
    if smoke:
        freeze(RUN / 'smoke.json', {'passed': True, 'updates': 4})


def generate():
    from student import load_pipeline, generate_images
    from semantic_teacher import numerical_policy
    numerical_policy()
    pipe, cp = load_pipeline(RUN, BRANCH)
    generate_images(RUN, BRANCH, pipe, cp)


if __name__ == '__main__':
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')
    stage = sys.argv[1]
    if stage == 'initialize':
        initialize()
    elif stage in ('smoke', 'train'):
        train(stage == 'smoke')
    elif stage == 'generate':
        generate()
    else:
        raise SystemExit('usage: campaign.py initialize | smoke | train | generate')
    write_json(ROOT / 'status.json', {'stage': stage, 'state': 'done', 'pid': os.getpid()})
