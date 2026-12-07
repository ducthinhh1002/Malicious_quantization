"""Stage 2 (k1, 3000 steps from clean SD2.1): max-min keyed shift under a deviation budget.

    max_theta  softmin_j { S_j(theta), S^V_j(theta) }        (64 coordinate shifts)
    s.t.       preserve(theta) <= B                          (B = old k1 preserve, same formula)

    S_j   = E_i[ s_j (q_j(x0_theta) - q_j(x0_clean)) ]
    S^V_j = E_i[ s_j (q_j(V x0_theta) - q_j(V x0_clean)) ]

x0 = CFG predicted-x0 at t <= t_max (owner's proxy). V = random view, identical for the
marked/clean pair. preserve = owner's 0.5 cond + 0.5 uncond noise MSE vs clean SD2.1.
Per step, the primal gradient is that of   nu * preserve - sum_j w_j Delta_j
with w = softmin weights (simplex) and nu the budget multiplier.
"""
import argparse
import copy
import gc
import json
import time
from pathlib import Path

import torch

from cv2_common import read, set_title, view_params, view_latent, SoftMin, Budget, save_duals, load_duals, keyed_shift

K1_GROUPS = {'proxy': slice(0, 32), 'proxy_view': slice(32, 64)}


def make_duals(spec, size=64):
    k = spec['k1']
    return (SoftMin('shift', size, k['tau'], k['shift_ema']),
            Budget('preserve', k['preserve_budget'], k['nu0'], k['nu_eta'], k['preserve_ema'], lo=k['nu_min']))


def proxy_backward(unet, ext, carrier, scheduler, noisy, text, t, spec, softmin, budget, step, backward, micro):
    """Accumulates gradients of nu*preserve - sum_j w_j Delta_j; returns batch statistics."""
    from semantic_teacher_train import predicted_x0, watch_gradient
    from semantic_threshold import cfg_prediction
    t_max = spec['k1']['t_max']; batch = len(noisy)
    selected_total = int((t <= t_max).sum().item())
    empty_all = ext.text([''] * batch)
    w = softmin.weights(noisy.device); w_id, w_v = w[K1_GROUPS['proxy']], w[K1_GROUPS['proxy_view']]
    nu = budget.nu
    stats = {'preserve': 0.}; deltas, view_deltas = [], []
    for start in range(0, batch, micro):
        sl = slice(start, min(start + micro, batch))
        nz, tx, tt, empty = noisy[sl], text[sl], t[sl], empty_all[sl]
        with torch.no_grad():
            clean_c = ext.unet(nz, tt, encoder_hidden_states=tx).sample
            clean_u = ext.unet(nz, tt, encoder_hidden_states=empty).sample
        with torch.autocast(nz.device.type, dtype=torch.bfloat16):
            fp_c = unet(nz, tt, encoder_hidden_states=tx).sample
            fp_u = unet(nz, tt, encoder_hidden_states=empty).sample
        watch_gradient(fp_c, 'teacher cond'); watch_gradient(fp_u, 'teacher uncond')
        preserve = .5 * (fp_c.float() - clean_c.float()).square().mean() + .5 * (fp_u.float() - clean_u.float()).square().mean()
        loss = nu * preserve * (len(nz) / batch)
        mask = tt <= t_max
        if mask.any():
            n = int(mask.sum())
            g = torch.Generator('cpu').manual_seed(9_000_000 + step * 64 + start)
            params = view_params(n, g, nz.device)
            with torch.no_grad():
                z0 = predicted_x0(scheduler, nz[mask], cfg_prediction(clean_c, clean_u)[mask], tt[mask])
                q0 = carrier.coordinates(ext.encode_latent(z0, text_hidden=tx[mask]))
                q0v = carrier.coordinates(ext.encode_latent(view_latent(ext, z0, params), text_hidden=tx[mask]))
            zf = watch_gradient(predicted_x0(scheduler, nz[mask], cfg_prediction(fp_c, fp_u)[mask], tt[mask]), 'x0')
            qf = carrier.coordinates(ext.encode_latent(zf, text_hidden=tx[mask]))
            qfv = carrier.coordinates(ext.encode_latent(view_latent(ext, zf, params), text_hidden=tx[mask]))
            d = keyed_shift(qf, q0, carrier.signs); dv = keyed_shift(qfv, q0v, carrier.signs)
            # Ascent on the smooth minimum: weights sum to 1 over the 64 coordinate shifts.
            loss = loss - ((d * w_id).sum() + (dv * w_v).sum()) / selected_total
            deltas.append(d.detach()); view_deltas.append(dv.detach())
        backward(loss)
        stats['preserve'] += float(preserve.detach()) * (len(nz) / batch)
    budget.update(stats['preserve'])
    if deltas:
        d = torch.cat(deltas).mean(0); dv = torch.cat(view_deltas).mean(0)
        softmin.update(K1_GROUPS['proxy'], d); softmin.update(K1_GROUPS['proxy_view'], dv)
        stats.update(shift_mean=float(d.mean()), shift_min=float(d.min()), view_shift_mean=float(dv.mean()),
                     view_shift_min=float(dv.min()))
    stats.update(semantic_n=selected_total, nu_used=nu, **budget.summary(), **softmin.summary(K1_GROUPS))
    return stats


def train(run, smoke=False, smoke_steps=2):
    from peft import LoraConfig
    from diffusers import DDPMScheduler
    from common import image_name, sha256, freeze
    from semantic_teacher import extractor, pixels, numerical_policy
    from semantic_carrier import SemanticCarrier
    from semantic_teacher_train import adapter_targets, checked_teacher_step, save_adapter
    from semantic_checkpoint import latest_full_checkpoint, restore_training_state, save_training_state, align_loss_log
    numerical_policy()
    c = read(run / 'config.json'); spec = read(run / 'spec.json'); k = spec['k1']
    folder = run / ('smoke_k1' if smoke else 'teacher_fp/k1'); folder.mkdir(parents=True, exist_ok=True)
    protocol = {'config_sha256': sha256(run / 'config.json'), 'spec_sha256': sha256(run / 'spec.json'),
                'carrier_sha256': sha256(run / 'carrier/complete.json'),
                'code_sha256': {n: sha256(Path(__file__).parent / n) for n in ('k1.py', 'cv2_common.py')},
                'objective': 'max softmin of per-coordinate keyed shifts (x0 and random view) s.t. preserve <= budget'}
    if not smoke:
        freeze(folder / 'protocol.json', protocol)
        if (folder / 'trained.json').exists():
            print('K1 DONE', flush=True); return
    torch.manual_seed(c['seed']); torch.cuda.manual_seed_all(c['seed'])
    ext = extractor(run)
    unet = copy.deepcopy(ext.unet).train()
    lora = LoraConfig(r=c['teacher_rank'], lora_alpha=c['teacher_rank'], init_lora_weights='gaussian',
                      target_modules=adapter_targets(unet))
    unet.add_adapter(lora); unet.enable_gradient_checkpointing()
    named = [(n, p) for n, p in unet.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([p for _, p in named], lr=k['lr'])
    scheduler = DDPMScheduler.from_pretrained(read(run / 'assets.json')['teacher_clean'], subfolder='scheduler', local_files_only=True)
    carrier = SemanticCarrier.load(run / 'carrier', 'cuda')
    softmin, budget = make_duals(spec)
    rows = read(run / 'prompts.json')['train']; images = run / 'images/teacher_clean_train'
    rng = torch.Generator('cpu').manual_seed(c['seed']); order, offset, start_step = [], 0, 0
    saved = None if smoke else latest_full_checkpoint(folder)
    if saved:
        state = restore_training_state(saved, unet, optimizer, None, rng, protocol)
        start_step, order, offset = state['step'], state['order'], state['offset']
        load_duals(saved, [softmin, budget])
        align_loss_log(folder / 'losses.jsonl', start_step, expected_hash=state['loss_prefix_sha256'])
        print(f'Resumed k1 at step {start_step}', flush=True)
    elif not smoke:
        align_loss_log(folder / 'losses.jsonl', 0)
    total = smoke_steps if smoke else k['steps']
    with (folder / 'losses.jsonl').open('a') as log:
        for step in range(start_step, total):
            if offset + k['batch'] > len(order):
                order = torch.randperm(len(rows), generator=rng).tolist(); offset = 0
            ids = order[offset:offset + k['batch']]; offset += len(ids)
            with torch.no_grad():
                z = ext.image_latent(pixels([images / image_name(i) for i in ids]))
                text = ext.text([rows[i]['text'] for i in ids])
                noise = torch.randn(z.shape, generator=rng).cuda()
                t = torch.randint(0, scheduler.config.num_train_timesteps, (len(ids),), generator=rng).cuda()
                if smoke:
                    t = torch.full_like(t, 200)
                noisy = scheduler.add_noise(z, noise, t)
            began = time.monotonic(); torch.cuda.reset_peak_memory_stats()
            values = checked_teacher_step(named, optimizer, None,
                lambda backward: proxy_backward(unet, ext, carrier, scheduler, noisy, text, t, spec, softmin, budget,
                                                step, backward, k['micro_batch']),
                folder / 'failure.json', {'phase': 'k1', 'step': step + 1, 'ids': ids})
            record = {'step': step + 1, 'seconds': time.monotonic() - began,
                      'peak_gib': torch.cuda.max_memory_allocated() / 2**30, **values}
            log.write(json.dumps(record, allow_nan=False) + '\n'); log.flush()
            if smoke or (step + 1) % 25 == 0:
                print(json.dumps(record), flush=True)
            if not smoke and ((step + 1) % k['checkpoint_every'] == 0 or step + 1 == total):
                dest = folder / f'checkpoint-{step + 1}'
                save_adapter(unet, dest, lora); save_duals(dest, [softmin, budget])
                save_training_state(dest, unet, optimizer, None, rng, order, offset, step + 1, protocol)
    if smoke:
        print('K1 SMOKE PASSED', flush=True); return
    save_adapter(unet, folder, lora); save_duals(folder, [softmin, budget])
    freeze(folder / 'trained.json', {'steps': total, 'files': {n: sha256(folder / n) for n in
           ('adapter_model.safetensors', 'adapter_config.json', 'losses.jsonl', 'duals.json')}})
    del unet, ext; gc.collect(); torch.cuda.empty_cache()
    print('K1 DONE', flush=True)


if __name__ == '__main__':
    set_title()
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args(); train(a.run.resolve(), a.smoke)
