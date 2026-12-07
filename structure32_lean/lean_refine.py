"""Structure32 refinement, the owner's method with the redundant machinery removed.

Every step (unchanged objective of threshold_cfg_v1):

    a_i = max(T - r0_i, 0)                                   T = tau + kappa*sigma, one number
    O   = preserve + 0.8 * ( E[(d_ij - a_i)^2] + 0.5 * same term after a VAE cycle )
    d_ij = s_j (q_ij(teacher) - q_ij(clean))

Every second step, on real 50-step samples x (paired with clean SD2.1 and k1 images):

    Q = quality distance of x to the clean image
    M = E[ max(0, max(T, score(x_k1)) - score(x))^2 ]        never fall below k1
    g = grad O + ||grad O|| * ( unit(grad Q) + unit(grad M) )

Then plain AdamW. Removed from refine600, with the evidence from its own log:
    QP projection / ProtectedAdamW   changed 22/300 native steps, step norm by <= 0.03%
    max gradient gain 100            reached by 2/600 auxiliary gradients
    quality/score fractions          both 1, so the rule above has no weights
    SHIFT_CAP, ramp                  never active (0 steps)
    sigma in the margin loss         cancelled by unit()
VARIANTS lists the two refinement versions that are run.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from common import read_json, write_json, freeze, sha256, image_name

FP_WEIGHT, CYCLE_WEIGHT, CFG = 0.8, 0.5, 7.5
BACKWARD_CALLS, NATIVE_EVERY, NATIVE_MICRO = 10, 2, 2
VARIANTS = {
    'trim': {'pixel': 0.1, 'structure': 0.25},   # only the inert machinery removed
    'lean': {'pixel': 0.0, 'structure': 0.0},    # additionally Q = LPIPS
}


def norm(grads):
    return float(sum(g.double().square().sum() for g in grads).sqrt())


def dense(grads, params):
    return [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(grads, params)]


def shift_loss(clean_q, marked_q, signs, target):
    clean_q, marked_q = clean_q.detach().float(), marked_q.float()
    a = (target - (clean_q * signs).mean(-1)).clamp_min(0).detach()
    return (marked_q - clean_q - a[:, None] * signs[None, :]).square().mean()


def rgb8(x):
    x = x.clamp(-1, 1)
    return x + (((x + 1) * 127.5).round() / 127.5 - 1 - x).detach()


def decode(vae, z):
    def call(v):
        return vae.decode(v / vae.config.scaling_factor).sample
    return checkpoint(call, z, use_reentrant=False).clamp(-1, 1)


def sample_tail(unet, scheduler, noise, hidden, steps):
    """The native PNDM trajectory; only the last BACKWARD_CALLS calls keep a graph."""
    scheduler.set_timesteps(steps, device=noise.device)
    cut = len(scheduler.timesteps) - BACKWARD_CALLS
    z = noise.float() * scheduler.init_noise_sigma

    def prediction(x, t, text):
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            return unet(x, t, encoder_hidden_states=text).sample
    for i, t in enumerate(scheduler.timesteps):
        with torch.set_grad_enabled(i >= cut):
            x = scheduler.scale_model_input(torch.cat([z, z]), t)
            out = checkpoint(prediction, x, t, hidden, use_reentrant=False) if i >= cut else prediction(x, t, hidden)
            u, c = out.float().chunk(2)
            z = scheduler.step(u + CFG * (c - u), t, z).prev_sample
    return z


class Teacher:
    def __init__(self, inputs):
        import lpips
        from diffusers import DDPMScheduler
        from peft import LoraConfig
        from semantic_teacher import extractor, numerical_policy
        from semantic_carrier import SemanticCarrier
        from student import load_adapter
        numerical_policy()
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.inputs = inputs
        self.source = Path(inputs['source_run'])
        self.config = read_json(self.source / 'config.json')
        calibration = read_json(self.source / 'teacher_fp/calibration_target.json')
        self.target = calibration['threshold'] + calibration['targets'][0]['kappa'] * calibration['sigma_clean']
        self.rows = read_json(self.source / 'prompts.json')['train']
        self.assets = read_json(self.source / 'assets.json')
        self.ext = extractor(self.source)
        self.unet = copy.deepcopy(self.ext.unet)
        load_adapter(self.unet, Path(inputs['k1']))
        self.lora = LoraConfig.from_pretrained(inputs['k1'])
        for name, p in self.unet.named_parameters():
            p.requires_grad_('lora_' in name)
        self.unet.train().enable_gradient_checkpointing()
        self.named = [(n, p) for n, p in self.unet.named_parameters() if p.requires_grad]
        self.params = [p for _, p in self.named]
        self.scheduler = DDPMScheduler.from_pretrained(self.assets['teacher_clean'], subfolder='scheduler',
                                                       local_files_only=True)
        self.carrier = SemanticCarrier.load(self.source / 'carrier', 'cuda')
        self.lpips = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)

    def files(self, ids, folder):
        return [Path(folder) / image_name(i) for i in ids]

    def prepare(self, ids, noise, t):
        from semantic_teacher import pixels
        with torch.no_grad():
            clean = pixels(self.files(ids, self.source / 'images/teacher_clean_train'))
            z = self.ext.image_latent(clean)
            text = self.ext.text([self.rows[i]['text'] for i in ids])
            noisy = self.scheduler.add_noise(z, noise.cuda(), t.cuda())
        return clean, text, noisy

    def objective(self, text, noisy, t):
        """O and its three terms; gradients are not taken here."""
        from semantic_teacher_train import predicted_x0
        from semantic_threshold import cfg_prediction
        ext = self.ext
        empty = ext.text([''] * len(noisy))
        with torch.no_grad():
            clean_c = ext.unet(noisy, t, encoder_hidden_states=text).sample
            clean_u = ext.unet(noisy, t, encoder_hidden_states=empty).sample
        with torch.autocast('cuda', dtype=torch.bfloat16):
            fp_c = self.unet(noisy, t, encoder_hidden_states=text).sample
            fp_u = self.unet(noisy, t, encoder_hidden_states=empty).sample
        preserve = (.5 * (fp_c.float() - clean_c.float()).square().mean()
                    + .5 * (fp_u.float() - clean_u.float()).square().mean())
        sem = cycle = preserve.new_zeros(())
        mask = t <= self.config['semantic_t_max']
        if mask.any():
            nz, tt, tx = noisy[mask], t[mask], text[mask]

            def coordinates(z):
                return self.carrier.coordinates(ext.encode_latent(z, text_hidden=tx))
            with torch.no_grad():
                z0 = predicted_x0(self.scheduler, nz, cfg_prediction(clean_c, clean_u)[mask], tt)
                q0 = coordinates(z0)
                q0_cycle = coordinates(ext.cycle(z0))
            z = predicted_x0(self.scheduler, nz, cfg_prediction(fp_c, fp_u)[mask], tt)
            sem = shift_loss(q0, coordinates(z), self.carrier.signs, self.target)
            cycle = shift_loss(q0_cycle, coordinates(ext.cycle(z)), self.carrier.signs, self.target)
        loss = preserve + FP_WEIGHT * (sem + CYCLE_WEIGHT * cycle)
        return loss, {'preserve': preserve, 'sem': sem, 'sem_cycle': cycle}

    def native(self, ids, clean, text):
        """Yields the per-image quality terms and margin loss of real samples, micro-batch by micro-batch."""
        from diffusers import PNDMScheduler
        from semantic_teacher import pixels
        for start in range(0, len(ids), NATIVE_MICRO):
            picked = ids[start:start + NATIVE_MICRO]
            sl = slice(start, start + len(picked))
            seeds = [self.config['seed'] * 1000000 + self.rows[i]['image_id'] for i in picked]
            noise = torch.cat([torch.randn((1, 4, 64, 64), generator=torch.Generator('cuda').manual_seed(s),
                                           device='cuda', dtype=torch.float16) for s in seeds])
            hidden = self.ext.text([''] * len(picked) + [self.rows[i]['text'] for i in picked]).half()
            scheduler = PNDMScheduler.from_pretrained(self.assets['teacher_clean'], subfolder='scheduler',
                                                      local_files_only=True)
            z = sample_tail(self.unet, scheduler, noise, hidden, self.config['inference_steps'])
            marked = rgb8(decode(self.ext.vae, z.float()))

            def score(rgb):
                return self.carrier.scalar_score(
                    self.ext.encode_latent(self.ext.image_latent(rgb), text_hidden=text[sl]))
            with torch.no_grad():
                reference = score(pixels(self.files(picked, self.inputs['k1_images'])))
                floor = reference.clamp_min(self.target)
            value = score(marked)
            yield {'marked': marked, 'paired': clean[sl], 'score': value, 'reference': reference,
                   'lpips': self.lpips(marked, clean[sl]).reshape(len(picked), -1).mean(1),
                   'margin': (floor - value).clamp_min(0).square()}

    def step_gradients(self, ids, noise, t, native, terms, backward):
        clean, text, noisy = self.prepare(ids, noise, t)
        loss, parts = self.objective(text, noisy, t.cuda())
        backward(loss)
        out = {'loss': float(loss.detach()), **{k: float(v.detach()) for k, v in parts.items()}}
        if not native:
            return out
        base = norm(dense([p.grad for p in self.params], self.params))
        qg = [torch.zeros_like(p) for p in self.params]
        mg = [torch.zeros_like(p) for p in self.params]
        lp, score, reference = [], [], []
        for part in self.native(ids, clean, text):
            quality = part['lpips']
            if terms['pixel']:
                quality = quality + terms['pixel'] * (part['marked'] - part['paired']).square().mean((1, 2, 3))
            if terms['structure']:
                from structure_margin_objectives import ms_ssim        # owner's file, used by `trim` only
                quality = quality + terms['structure'] * (1 - ms_ssim((part['marked'] + 1) / 2, (part['paired'] + 1) / 2))
            g_q = torch.autograd.grad(quality.sum() / len(ids), self.params, retain_graph=True, allow_unused=True)
            g_m = torch.autograd.grad(part['margin'].sum() / len(ids), self.params, allow_unused=True)
            with torch.no_grad():
                for a, b, c, d in zip(qg, mg, dense(g_q, self.params), dense(g_m, self.params)):
                    a.add_(c); b.add_(d)
            lp += part['lpips'].tolist(); score += part['score'].tolist(); reference += part['reference'].tolist()
        with torch.no_grad():
            for grads in (qg, mg):
                length = norm(grads)
                if length > 1e-12:
                    for p, g in zip(self.params, grads):
                        if p.grad is None:
                            p.grad = g * (base / length)
                        else:
                            p.grad.add_(g, alpha=base / length)
        mean = lambda v: sum(v) / len(v)
        out.update(quality_lpips=mean(lp), native_score=mean(score), baseline_score=mean(reference))
        return out


def train(inputs, out, variant, steps, smoke):
    from semantic_teacher_train import checked_teacher_step, save_adapter
    from semantic_checkpoint import latest_full_checkpoint, restore_training_state, save_training_state, align_loss_log
    out.mkdir(parents=True, exist_ok=True)
    if not smoke and (out / 'trained.json').exists():
        print('TRAINED', variant, flush=True)
        return
    model = Teacher(inputs)
    c, terms = model.config, VARIANTS[variant]
    if not smoke:
        protocol = {'variant': variant, 'terms': terms, 'steps': steps, 'target': model.target,
                    'k1_adapter': sha256(Path(inputs['k1']) / 'adapter_model.safetensors'),
                    'k1_images': sha256(Path(inputs['k1_images']) / 'image_hashes.json'),
                    'carrier': sha256(model.source / 'carrier/complete.json'), 'code': sha256(__file__)}
        freeze(out / 'protocol.json', protocol)
    torch.manual_seed(c['seed']); torch.cuda.manual_seed_all(c['seed'])
    optimizer = torch.optim.AdamW(model.params, lr=c['teacher_lr'])
    rng = torch.Generator('cpu').manual_seed(c['seed'])
    order, offset, start, history = [], 0, 0, []
    if not smoke:
        saved = latest_full_checkpoint(out)
        if saved:
            state = restore_training_state(saved, model.unet, optimizer, None, rng, protocol)
            start, order, offset = state['step'], state['order'], state['offset']
            align_loss_log(out / 'losses.jsonl', start, expected_hash=state['loss_prefix_sha256'])
        else:
            align_loss_log(out / 'losses.jsonl', 0)
    with (out / ('smoke.jsonl' if smoke else 'losses.jsonl')).open('w' if smoke else 'a') as log:
        for step in range(start, steps):
            if offset + c['teacher_batch'] > len(order):
                order = torch.randperm(len(model.rows), generator=rng).tolist()
                offset = 0
            ids = order[offset:offset + c['teacher_batch']]
            offset += len(ids)
            noise = torch.randn((len(ids), 4, 64, 64), generator=rng)
            t = torch.randint(0, model.scheduler.config.num_train_timesteps, (len(ids),), generator=rng)
            native = (step + 1) % NATIVE_EVERY == 0
            began = time.monotonic(); torch.cuda.reset_peak_memory_stats()
            values = checked_teacher_step(
                model.named, optimizer, None,
                lambda backward: model.step_gradients(ids, noise, t, native, terms, backward),
                out / 'failure.json', {'step': step + 1, 'image_indices': ids})
            record = {'step': step + 1, 'seconds': time.monotonic() - began,
                      'peak_gib': torch.cuda.max_memory_allocated() / 2**30, **values}
            history.append(record)
            log.write(json.dumps(record, allow_nan=False) + '\n'); log.flush()
            if smoke or (step + 1) % 10 == 0:
                print(json.dumps(record), flush=True)
            if not smoke and ((step + 1) % 100 == 0 or step + 1 == steps):
                dest = out / f'checkpoint-{step + 1}'
                save_adapter(model.unet, dest, model.lora)
                save_training_state(dest, model.unet, optimizer, None, rng, order, offset, step + 1, protocol)
    if smoke:
        return history
    save_adapter(model.unet, out, model.lora)
    write_json(out / 'trained.json', {'steps': steps, 'variant': variant,
                                      'adapter_sha256': sha256(out / 'adapter_model.safetensors')})
    print('TRAINED', variant, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    train(read_json(a.inputs), a.out, a.variant, a.steps, a.smoke)
