"""Pinned full UNet trainer (as the earlier full-FT SD student), without validation/early stopping.

Deterministic seedable sampler with explicit epochs, absolute LR cooldown (schedule.py), no skipped updates,
all UNet parameters trainable (VAE / text encoder frozen), exact mid-epoch resume, train loss log.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HARNESS = Path('/var/lib/vllm/harness')
sys.path[:0] = [str(ROOT), str(HARNESS)]
from common import read_json, sha256  # noqa: E402


def append(path, row):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(row) + '\n')


def patch(source):
    def put(marker, new):
        nonlocal source
        if source.count(marker) != 1:
            raise RuntimeError('pinned trainer changed: ' + marker.strip()[:60])
        source = source.replace(marker, new)
    m = '    for epoch in range(first_epoch, args.num_train_epochs):\n'
    put(m, m + '        train_dataloader.set_epoch(epoch)\n')
    m = '                global_step += 1\n'
    put(m, "                if accelerator.optimizer_step_was_skipped:raise RuntimeError('Skipped optimizer update')\n" + m)
    m = '    text_encoder.requires_grad_(False)\n'
    put(m, m + "    assert all(p.requires_grad for p in unet.parameters())\n"
               "    assert not any(p.requires_grad for p in vae.parameters())\n"
               "    assert not any(p.requires_grad for p in text_encoder.parameters())\n"
               "    assert not any('lora' in n.lower() for n,p in unet.named_parameters())\n"
               "    print('FULL_UNET_TRAINABLE_PARAMETERS',sum(p.numel() for p in unet.parameters()),flush=True)\n")
    m = '                accelerator.log({"train_loss": train_loss}, step=global_step)\n'
    put(m, "                append_metrics(Path(args.output_dir).parents[1]/'metrics/train_loss.jsonl', "
           "{'step':global_step,'loss':train_loss,'learning_rate':lr_scheduler.get_last_lr()[0]})\n" + m)
    m = '        if accelerator.is_main_process:\n            if args.validation_prompts is not None and epoch % args.validation_epochs == 0:'
    put(m, '        if global_step >= args.max_train_steps:break\n' + m)
    m = '        for step, batch in enumerate(train_dataloader):\n'
    put(m, "        resume_skip=initial_global_step % num_update_steps_per_epoch if epoch==first_epoch else 0\n"
           "        active_loader=accelerator.skip_first_batches(train_dataloader,resume_skip) if resume_skip else train_dataloader\n"
           "        for step, batch in enumerate(active_loader):\n")
    source = source.replace('global_step = int(path.split("-")[1])', 'global_step = int(path.split("-")[-1])')
    return source


def main():
    import torch
    from accelerate import Accelerator, DataLoaderConfiguration
    from schedule import learning_rate_factor
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')
    p = argparse.ArgumentParser(); p.add_argument('--identity', required=True)
    a, args = p.parse_known_args()
    identity = read_json(a.identity)
    trainer = HARNESS / 'vendor/diffusers/train_text_to_image.py'
    if sha256(trainer) != identity['trainer_sha256']:
        raise RuntimeError('trainer changed')

    class DeterministicAccelerator(Accelerator):
        def __init__(self, *args, **kw):
            kw['dataloader_config'] = DataLoaderConfiguration(use_seedable_sampler=True, data_seed=0)
            super().__init__(*args, **kw)
            assert self.num_processes == 1 and self.gradient_accumulation_steps == 1

    ns = {'Path': Path, 'append_metrics': append, '__name__': 'full_student_trainer', '__file__': str(trainer)}
    exec(compile(patch(trainer.read_text()), str(trainer), 'exec'), ns)
    ns['Accelerator'] = DeterministicAccelerator

    def scheduler(name, optimizer, **kw):
        assert name == 'constant' and kw['num_warmup_steps'] == 0
        return torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    ns['get_scheduler'] = scheduler
    sys.argv = [str(trainer), *args]
    ns['main']()


if __name__ == '__main__':
    main()
