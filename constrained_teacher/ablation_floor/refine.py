"""Stage 3 (refine, 600 steps from k1): same problem, constraints also on real samples.

    min_theta  preserve(theta)
    s.t.       proxy constraints of k1 (duals carried over)
               E_i[ s_j (q_j(x_theta) - q_j(x_clean)) ]        >= mu_native   for all j
               E_i[ s_j (q_j(V x_theta) - q_j(V x_clean)) ]    >= mu_native   for all j
               E_i[ LPIPS(x_theta, x_clean) ]                   <= lpips_max

x_theta = full 50-step PNDM sample of the teacher (owner's native trajectory, gradient
through the last K calls), x_clean = paired clean SD2.1 training image (same prompt/seed).
Removed vs owner refine: projection/ProtectedAdamW, gradient-norm balancing, MS-SSIM,
pixel MSE, k1 reference-score targets, tau/kappa targets.
"""
import argparse
import copy
import gc
import json
import time
from pathlib import Path

import torch

from cv2_common import (read, set_title, view_params, image_view_latent, decode, rgb8, sample_tail,
                        Constraint, save_duals, load_duals, keyed_shift)
from k1 import make_constraints, proxy_backward


def native_constraints(spec):
    r = spec['refine']
    return [Constraint('native', 32, r['mu_native'], r['lam0'], r['rho'], r['eta']),
            Constraint('native_view', 32, r['mu_native'], r['lam0'], r['rho'], r['eta']),
            Constraint('lpips', 1, r['lpips_max'], r['lpips_lam0'], r['lpips_rho'], r['lpips_eta'], upper=True)]


def native_backward(model, ids, step):
    """Gradients of the native part of the Lagrangian (accumulated into .grad)."""
    from diffusers import PNDMScheduler
    from common import image_name
    from semantic_teacher import pixels
    r, ext, carrier = model.spec['refine'], model.ext, model.carrier
    con_n, con_v, con_q = model.native
    m_n = con_n.multipliers('cuda'); m_v = con_v.multipliers('cuda'); m_q = float(con_q.multipliers('cuda')[0])
    n_total = len(ids); deltas, view_deltas, lp_all = [], [], []
    for start in range(0, n_total, r['native_micro_batch']):
        picked = ids[start:start + r['native_micro_batch']]; n = len(picked)
        prompts = [model.rows[i]['text'] for i in picked]
        seeds = [model.c['seed'] * 1000000 + model.rows[i]['image_id'] for i in picked]
        initial = torch.cat([torch.randn((1, 4, 64, 64), generator=torch.Generator('cuda').manual_seed(s),
                                         device='cuda', dtype=torch.float16) for s in seeds])
        hidden = ext.text([''] * n + prompts).half()
        sched = PNDMScheduler.from_pretrained(model.assets['teacher_clean'], subfolder='scheduler', local_files_only=True)
        latent = sample_tail(model.unet, sched, initial, hidden, model.c['inference_steps'], r['backward_calls'])
        marked = rgb8(decode(ext.vae, latent.float()))
        with torch.no_grad():
            clean = pixels([model.run / 'images/teacher_clean_train' / image_name(i) for i in picked])
            text = ext.text(prompts)
        params = view_params(n, torch.Generator('cpu').manual_seed(7_000_000 + step * 64 + start), marked.device)
        with torch.no_grad():
            qc = carrier.coordinates(ext.encode_latent(ext.image_latent(clean), text_hidden=text))
            qcv = carrier.coordinates(ext.encode_latent(image_view_latent(ext, clean, params), text_hidden=text))
        qm = carrier.coordinates(ext.encode_latent(ext.image_latent(marked), text_hidden=text))
        qmv = carrier.coordinates(ext.encode_latent(image_view_latent(ext, marked, params), text_hidden=text))
        d = keyed_shift(qm, qc, carrier.signs); dv = keyed_shift(qmv, qcv, carrier.signs)
        lp = model.perceptual(marked, clean).reshape(n)
        loss = (m_q * lp.sum() - (d * m_n).sum() - (dv * m_v).sum()) / n_total
        loss.backward()
        deltas.append(d.detach()); view_deltas.append(dv.detach()); lp_all.append(lp.detach())
        del latent, marked, qm, qmv, d, dv, lp, loss
    d = torch.cat(deltas); dv = torch.cat(view_deltas); lp = torch.cat(lp_all)
    g_n = con_n.update(d.mean(0)); g_v = con_v.update(dv.mean(0)); g_q = con_q.update(lp.mean().reshape(1))
    return {'native_shift_mean': float(d.mean()), 'native_shift_min_bit': float(d.mean(0).min()),
            'native_view_shift_mean': float(dv.mean()), 'native_view_shift_min_bit': float(dv.mean(0).min()),
            'native_lpips': float(lp.mean()), 'native_score': float((d.mean(1)).mean()),
            **con_n.summary(g_n), **con_v.summary(g_v), **con_q.summary(g_q)}


class Model:
    def __init__(self, run, source):
        import lpips
        from diffusers import DDPMScheduler
        from peft import LoraConfig
        from semantic_teacher import extractor, numerical_policy
        from semantic_carrier import SemanticCarrier
        from student import load_adapter
        numerical_policy()
        torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.run = run; self.c = read(run / 'config.json'); self.spec = read(run / 'spec.json')
        self.assets = read(run / 'assets.json'); self.rows = read(run / 'prompts.json')['train']
        self.ext = extractor(run)
        self.unet = copy.deepcopy(self.ext.unet)
        if source is not None:
            load_adapter(self.unet, source); self.lora = LoraConfig.from_pretrained(str(source))
        else:  # smoke without a finished k1
            from semantic_teacher_train import adapter_targets
            self.lora = LoraConfig(r=self.c['teacher_rank'], lora_alpha=self.c['teacher_rank'],
                                   init_lora_weights='gaussian', target_modules=adapter_targets(self.unet))
            self.unet.add_adapter(self.lora)
        for n, p in self.unet.named_parameters():
            p.requires_grad_('lora_' in n)
        self.unet.train().enable_gradient_checkpointing()
        self.named = [(n, p) for n, p in self.unet.named_parameters() if p.requires_grad]
        self.scheduler = DDPMScheduler.from_pretrained(self.assets['teacher_clean'], subfolder='scheduler', local_files_only=True)
        self.carrier = SemanticCarrier.load(run / 'carrier', 'cuda')
        self.perceptual = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)
        self.proxy = make_constraints(self.spec)
        self.native = native_constraints(self.spec)
        if source is not None:
            load_duals(source, self.proxy)

    def compute(self, ids, noise, t, step, backward, force_native=False):
        from common import image_name
        from semantic_teacher import pixels
        r = self.spec['refine']
        with torch.no_grad():
            z = self.ext.image_latent(pixels([self.run / 'images/teacher_clean_train' / image_name(i) for i in ids]))
            text = self.ext.text([self.rows[i]['text'] for i in ids])
            noisy = self.scheduler.add_noise(z, noise.cuda(), t.cuda())
        values = proxy_backward(self.unet, self.ext, self.carrier, self.scheduler, noisy, text, t.cuda(), self.spec,
                                self.proxy, step, backward, self.spec['k1']['micro_batch'])
        if force_native or (step + 1) % r['native_every'] == 0:
            values.update(native_active=True, **native_backward(self, ids[:r['native_batch']], step))
        else:
            values['native_active'] = False
        return values


def train(run, smoke=False):
    from common import sha256, freeze
    from semantic_teacher_train import checked_teacher_step, save_adapter
    from semantic_checkpoint import latest_full_checkpoint, restore_training_state, save_training_state, align_loss_log
    c = read(run / 'config.json'); spec = read(run / 'spec.json'); r = spec['refine']
    k1 = run / 'teacher_fp/k1'
    folder = run / ('smoke_refine' if smoke else 'teacher_fp/refined'); folder.mkdir(parents=True, exist_ok=True)
    if not smoke and not (k1 / 'trained.json').exists():
        raise RuntimeError('k1 must finish before refinement')
    protocol = {'config_sha256': sha256(run / 'config.json'), 'spec_sha256': sha256(run / 'spec.json'),
                'carrier_sha256': sha256(run / 'carrier/complete.json'),
                'k1_adapter_sha256': None if smoke else sha256(k1 / 'adapter_model.safetensors'),
                'code_sha256': {n: sha256(Path(__file__).parent / n) for n in ('refine.py', 'k1.py', 'cv2_common.py')},
                'objective': 'min preserve s.t. proxy+native keyed shift >= mu (image and view), LPIPS <= max'}
    if not smoke:
        freeze(folder / 'protocol.json', protocol)
        if (folder / 'trained.json').exists():
            print('REFINE DONE', flush=True); return
    torch.manual_seed(c['seed']); torch.cuda.manual_seed_all(c['seed'])
    model = Model(run, None if smoke else k1)
    optimizer = torch.optim.AdamW([p for _, p in model.named], lr=r['lr'])
    rng = torch.Generator('cpu').manual_seed(c['seed'] + 1); order, offset, start = [], 0, 0
    saved = None if smoke else latest_full_checkpoint(folder)
    if saved:
        state = restore_training_state(saved, model.unet, optimizer, None, rng, protocol)
        start, order, offset = state['step'], state['order'], state['offset']
        load_duals(saved, model.proxy + model.native)
        align_loss_log(folder / 'losses.jsonl', start, expected_hash=state['loss_prefix_sha256'])
        print(f'Resumed refine at step {start}', flush=True)
    elif not smoke:
        align_loss_log(folder / 'losses.jsonl', 0)
    total = 1 if smoke else r['steps']; batch = spec['k1']['batch']
    with (folder / 'losses.jsonl').open('a') as log:
        for step in range(start, total):
            if offset + batch > len(order):
                order = torch.randperm(len(model.rows), generator=rng).tolist(); offset = 0
            ids = order[offset:offset + batch]; offset += len(ids)
            noise = torch.randn((len(ids), 4, 64, 64), generator=rng)
            t = torch.randint(0, model.scheduler.config.num_train_timesteps, (len(ids),), generator=rng)
            if smoke:
                t = torch.full_like(t, 200)
            began = time.monotonic(); torch.cuda.reset_peak_memory_stats()
            values = checked_teacher_step(model.named, optimizer, None,
                lambda backward: model.compute(ids, noise, t, step, backward, force_native=smoke),
                folder / 'failure.json', {'phase': 'refine', 'step': step + 1, 'ids': ids})
            record = {'step': step + 1, 'seconds': time.monotonic() - began,
                      'peak_gib': torch.cuda.max_memory_allocated() / 2**30, **values}
            log.write(json.dumps(record, allow_nan=False) + '\n'); log.flush()
            if smoke or (step + 1) % 10 == 0:
                print(json.dumps(record), flush=True)
            if not smoke and ((step + 1) % r['checkpoint_every'] == 0 or step + 1 == total):
                dest = folder / f'checkpoint-{step + 1}'
                save_adapter(model.unet, dest, model.lora); save_duals(dest, model.proxy + model.native)
                save_training_state(dest, model.unet, optimizer, None, rng, order, offset, step + 1, protocol)
    if smoke:
        print('REFINE SMOKE PASSED', flush=True); return
    save_adapter(model.unet, folder, model.lora); save_duals(folder, model.proxy + model.native)
    freeze(folder / 'trained.json', {'steps': total, 'files': {n: sha256(folder / n) for n in
           ('adapter_model.safetensors', 'adapter_config.json', 'losses.jsonl', 'duals.json')}})
    del model; gc.collect(); torch.cuda.empty_cache()
    print('REFINE DONE', flush=True)


if __name__ == '__main__':
    set_title()
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args(); train(a.run.resolve(), a.smoke)
