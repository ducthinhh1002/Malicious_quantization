"""SD3.5 teacher + SD2.1 carrier/reader (SD35_SD21verifier.txt): copy of the clean two-phase SD3.5 code (structure32_sd35/
method.py, sha256 00726f3f...) with only the semantic reader/carrier replaced and both W branches routed through RGB.

    teacher           SD3.5 Medium MMDiT + LoRA (trained); clean SD3.5 (adapter off), SD3.5 VAE, SD3.5 text encoders frozen
    reader / carrier  frozen SD2.1 Structure32 reader (SD2.1 VAE encoder posterior mean, clean SD2.1 UNet at t = 0 with SD2.1
                      prompt conditioning, mid-block, GAP -> 1280) + the old SD2.1 carrier ea4aefe8 (PCA basis, 32 PCs, mean,
                      sigma, key, bit order) and its calibration (target T) - all reused unchanged, nothing refitted
    W image branch    predicted clean SD3.5 latent -> SD3.5 VAE decoder -> RGB -> SD2.1 reader -> SD2.1 carrier
    W cycle branch    predicted clean SD3.5 latent -> SD3.5 VAE decoder -> SD3.5 VAE-cycle exactly as the v35 code
                      (encode posterior mean -> decode -> clamp -> encode) -> SD3.5 VAE decoder -> RGB -> SD2.1 reader -> carrier
    everything else   unchanged: P, W formula (shift_loss, mean over the two branches), two phases (k1 3000 / refine 600 native),
                      AdamW, learning rates, batch, schedule, LPIPS/M refine gradients, 40-step native generation.
The differentiable RGB hand-off has no PIL/NumPy/PNG and no no_grad/detach on the teacher path.
Outputs live in ROOT = /var/lib/sd35_sd21reader only.

--- original docstring of the code base ---
Structure32 teacher on SD3.5 Medium: the coefficient-free two-phase method, frozen SD2.1 reader.

Same detector as the SD2.1 teacher: carrier ea4aefe8... (32 PCA coordinates of the SD2.1 mid-block reader,
signs = the 32-bit key) and the same target T = tau + kappa*sigma = 0.6394. Only the generator changes:

    teacher      SD3.5 Medium MMDiT + LoRA r32 (attention projections of both streams), flow matching
    x0 path      predicted x0 = x_t - sigma * v_cfg (SD3.5 latent)  -> SD3.5 VAE decode -> RGB [-1, 1]
    W            mean over {image, cycle} of E[(d_ij - a_i)^2], d = s * (q(teacher) - q(clean SD3.5)),
                 image = SD2.1 VAE posterior mean of the decoded image, cycle = SD2.1 VAE decode/encode of it;
                 on the lower half of the training noise levels (t index <= 500 of 1000, as t <= 500 before)
    P            mean of cond / uncond velocity MSE to clean SD3.5
    k1           3000 steps from clean SD3.5, AdamW 1e-4:   g = grad (P + W)
    refine        600 steps from k1, AdamW 1e-5, every second step on real 40-step samples x:
                 Q = LPIPS(x, x_clean), M = max(0, max(T, score(x_k1)) - score(x))^2
                 g = grad O + ||grad O|| (unit grad Q + unit grad M)

Native generation everywhere: diffusers StableDiffusion3Pipeline, BF16, 40 steps, CFG 4.5, 512x512,
seed = image_id (config seed 0), merged weights only.

S32_VERIFIER=sd35: the SD2.1 reader is replaced everywhere (W, M, evaluation) by an SD3.5 verifier (reader35.py):
features of the clean SD3.5 MMDiT (12 of 24 blocks, t = 0) on the SD3.5 VAE latent; its own PCA carrier (clean SD3.5 train
images), its own threshold / sigma / T (clean SD3.5 calibration images). Everything else is unchanged; outputs in ROOT/v35.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from common import read_json, write_json, freeze, sha256, image_name

ROOT = Path('/var/lib/sd35_sd21reader')
SOURCE = Path('/var/lib/structure32_student12500/runs/structure32')
MODEL = ROOT / 'models/sd35m'
# S32_VERIFIER=sd35 selects the SD3.5 verifier (reader35.py); its carrier, threshold, teacher and images live in ROOT/v35.
# Clean SD3.5 images are shared (ROOT/images/clean_*). Default sd21 keeps the frozen SD2.1 verifier and ROOT layout.
VERIFIER = 'sd21'                    # this experiment: SD2.1 reader/carrier only (S32_VERIFIER is ignored)
if os.environ.get('S32_VERIFIER', 'sd21') != 'sd21':
    raise SystemExit('this experiment uses the SD2.1 reader only')
RUN = ROOT if VERIFIER == 'sd21' else ROOT / 'v35'
STAGES = {'k1': {'steps': 3000, 'lr': 1e-4, 'native': False},
          'refine': {'steps': 600, 'lr': 1e-5, 'native': True},
          'refine2': {'steps': 600, 'lr': 1e-5, 'native': True}}   # 600 more refine steps, continuing refine's state
BATCH, NATIVE_EVERY, NATIVE_MICRO, BACKWARD_CALLS = 4, 2, 2, 10
STEPS, CFG, RES, GEN_BATCH, CHANNELS = 40, 4.5, 512, 16, 16
LORA_SUFFIX = ('to_q', 'to_k', 'to_v', 'to_out.0', 'add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out')


# ---------------------------------------------------------------- shared helpers
def carrier_dir():
    return SOURCE / 'carrier' if VERIFIER == 'sd21' else RUN / 'carrier'


def calibration_path():
    return SOURCE / 'teacher_fp/calibration_target.json' if VERIFIER == 'sd21' else RUN / 'calibration_target.json'


def norm(grads):
    return float(sum(g.double().square().sum() for g in grads).sqrt())


def dense(grads, params):
    return [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(grads, params)]


@torch.no_grad()
def add_equal_norm(params, objectives):
    """g <- g + ||g|| * sum_k unit(g_k). An objective with zero gradient adds nothing."""
    base = norm(dense([p.grad for p in params], params))
    lengths = [norm(grads) for grads in objectives]
    for grads, length in zip(objectives, lengths):
        if length > 1e-12:
            for p, g in zip(params, grads):
                if p.grad is None:
                    p.grad = g * (base / length)
                else:
                    p.grad.add_(g, alpha=base / length)
    return base, lengths


def shift_loss(clean_q, marked_q, signs, target):
    clean_q, marked_q = clean_q.detach().float(), marked_q.float()
    a = (target - (clean_q * signs).mean(-1)).clamp_min(0).detach()
    return (marked_q - clean_q - a[:, None] * signs[None, :]).square().mean()


def rgb8(x):
    x = x.clamp(-1, 1)
    return x + (((x + 1) * 127.5).round() / 127.5 - 1 - x).detach()


def prompts():
    return read_json(SOURCE / 'prompts.json')


def seeds(rows):
    return [read_json(SOURCE / 'config.json')['seed'] * 1000000 + r['image_id'] for r in rows]


def lora_targets(transformer):
    targets = sorted(n for n, _ in transformer.named_modules() if any(n.endswith('.' + s) for s in LORA_SUFFIX))
    if not targets:
        raise RuntimeError('no LoRA targets')
    return targets


def model_identity():
    info = read_json(ROOT / 'models/sd35m.json')
    files = sorted(p for p in MODEL.rglob('*') if p.is_file() and '.cache' not in p.parts)
    return {'repo': info['repo'], 'revision': info['revision'],
            'files': {str(p.relative_to(MODEL)): p.stat().st_size for p in files}}


def load_pipe(transformer=None, vae=None):
    from diffusers import StableDiffusion3Pipeline
    extra = {k: v for k, v in (('transformer', transformer), ('vae', vae)) if v is not None}
    pipe = StableDiffusion3Pipeline.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16, local_files_only=True, **extra).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    return pipe


def valid_image(path):
    from PIL import Image
    try:
        with Image.open(path) as im:
            return im.size == (RES, RES)
    except Exception:
        return False


def generate_set(pipe, split, label, identity):
    """Ordinary native generation (no supplied latents), resumable, frozen manifest."""
    rows = prompts()[split]
    out = (ROOT if label.startswith('clean_') else RUN) / 'images' / label
    out.mkdir(parents=True, exist_ok=True)
    s = seeds(rows)
    freeze(out / 'generation.json', {'model': identity, 'split': split, 'prompts_sha256': sha256(SOURCE / 'prompts.json'),
                                     'seeds': s, 'steps': STEPS, 'cfg': CFG, 'resolution': RES, 'batch_size': GEN_BATCH,
                                     'dtype': 'bfloat16', 'scheduler': type(pipe.scheduler).__name__, 'native': True})
    if (out / 'image_hashes.json').exists():
        frozen = read_json(out / 'image_hashes.json')
        if len(frozen) != len(rows) or any(sha256(out / r['file_name']) != r['sha256'] for r in frozen):
            raise RuntimeError(f'generated dataset changed: {label}')
        return out
    for start in range(0, len(rows), GEN_BATCH):
        batch = rows[start:start + GEN_BATCH]
        paths = [out / image_name(start + j) for j in range(len(batch))]
        if all(valid_image(p) for p in paths):
            continue
        generators = [torch.Generator('cuda').manual_seed(x) for x in s[start:start + len(batch)]]
        with torch.inference_mode():
            latent = pipe([r['text'] for r in batch], generator=generators, num_inference_steps=STEPS, guidance_scale=CFG,
                          height=RES, width=RES, output_type='latent').images
            if not torch.isfinite(latent).all():
                raise ValueError('nonfinite generated latent')
            image = pipe.vae.decode(latent / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor).sample
            if not torch.isfinite(image).all():
                raise ValueError('nonfinite decoded image')
            images = pipe.image_processor.postprocess(image, output_type='pil')
        for image, p in zip(images, paths):
            tmp = p.with_suffix('.partial.png'); image.save(tmp); tmp.replace(p)
        print(f'{label}: {start + len(batch)}/{len(rows)}', flush=True)
    entries = [{'file_name': image_name(i), 'text': r['text'], 'seed': s[i], 'sha256': sha256(out / image_name(i))}
               for i, r in enumerate(rows)]
    with (out / 'metadata.jsonl').open('w', encoding='utf8') as f:
        for r in entries:
            f.write(json.dumps({k: r[k] for k in ('file_name', 'text')}) + '\n')
    freeze(out / 'image_hashes.json', entries)
    return out


def pixels(files):
    from semantic_teacher import pixels as load
    return load(files)


# ---------------------------------------------------------------- teacher
class Teacher:
    def __init__(self, adapter=None):
        import lpips
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel
        from peft import LoraConfig
        from semantic_carrier import SemanticCarrier
        from semantic_teacher import extractor, numerical_policy
        from student import load_adapter
        numerical_policy()
        self.config = read_json(SOURCE / 'config.json')
        calibration = read_json(calibration_path())
        self.target = calibration['threshold'] + calibration['targets'][0]['kappa'] * calibration['sigma_clean']
        self.rows = prompts()['train']
        self.carrier = SemanticCarrier.load(carrier_dir(), 'cuda')
        if VERIFIER == 'sd21':
            self.ext = extractor(SOURCE)                                 # frozen SD2.1 reader, FP32
            for m in (self.ext.vae, self.ext.unet, self.ext.text_encoder):
                m.eval().requires_grad_(False)
            if any(p.requires_grad for m in (self.ext.vae, self.ext.unet, self.ext.text_encoder) for p in m.parameters()):
                raise RuntimeError('SD2.1 reader must be frozen')
        self.transformer = SD3Transformer2DModel.from_pretrained(str(MODEL), subfolder='transformer', torch_dtype=torch.float32,
                                                                 local_files_only=True).cuda()
        self.vae = AutoencoderKL.from_pretrained(str(MODEL), subfolder='vae', torch_dtype=torch.float32, local_files_only=True).cuda()
        self.vae.eval().requires_grad_(False)
        self.pipe = load_pipe(self.transformer, self.vae)                # text encoders (BF16) only are used from it
        if VERIFIER == 'sd35':                                           # frozen clean SD3.5 reader: own FP32 transformer copy
            from reader35 import Reader35
            self.ext = Reader35(self.pipe, self.vae, SD3Transformer2DModel.from_pretrained(
                str(MODEL), subfolder='transformer', torch_dtype=torch.float32, local_files_only=True).cuda())
        torch.manual_seed(self.config['seed']); torch.cuda.manual_seed_all(self.config['seed'])
        if adapter is None:
            rank = self.config['teacher_rank']
            self.lora = LoraConfig(r=rank, lora_alpha=rank, init_lora_weights='gaussian', target_modules=lora_targets(self.transformer))
            self.transformer.add_adapter(self.lora)
        else:
            load_adapter(self.transformer, adapter)
            self.lora = LoraConfig.from_pretrained(str(adapter))
        for name, p in self.transformer.named_parameters():
            p.requires_grad_('lora_' in name)
        self.transformer.train().enable_gradient_checkpointing()
        self.named = [(n, p) for n, p in self.transformer.named_parameters() if p.requires_grad]
        self.params = [p for _, p in self.named]
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(MODEL), subfolder='scheduler', local_files_only=True)
        self.sigmas = self.scheduler.sigmas.clone().float().flip(0)       # ascending noise level, index t in [0, 1000)
        if len(self.sigmas) != 1000:
            raise RuntimeError('unexpected training schedule')
        self.empty = self.text35([''])
        self.lpips = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)

    def text35(self, texts):
        with torch.no_grad():
            pe, _, pp, _ = self.pipe.encode_prompt(prompt=texts, prompt_2=None, prompt_3=None, device='cuda',
                                                   do_classifier_free_guidance=False, max_sequence_length=256)
        return pe.float(), pp.float()

    def velocity(self, x, timestep, pe, pp):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.transformer(hidden_states=x, encoder_hidden_states=pe, pooled_projections=pp,
                                    timestep=timestep, return_dict=False)[0].float()

    def pair(self, x, timestep, pe, pp):
        """(uncond, cond) velocities in one batch."""
        n = len(x)
        out = self.velocity(torch.cat([x, x]), torch.cat([timestep, timestep]),
                            torch.cat([self.empty[0].expand(n, -1, -1), pe]), torch.cat([self.empty[1].expand(n, -1), pp]))
        return out.chunk(2)

    def decode(self, z):
        def call(v):
            return self.vae.decode(v / self.vae.config.scaling_factor + self.vae.config.shift_factor).sample
        if torch.is_grad_enabled() and z.requires_grad:
            return checkpoint(call, z, use_reentrant=False).clamp(-1, 1)
        return call(z).clamp(-1, 1)

    def cycle35_rgb(self, image):
        """SD3.5 VAE-cycle of the v35 code on the decoded image, then the SD3.5 VAE decoder back to RGB (differentiable)."""
        def call(x):
            vae = self.vae
            enc = lambda v: (vae.encode(v).latent_dist.mean - vae.config.shift_factor) * vae.config.scaling_factor
            dec = lambda z: vae.decode(z / vae.config.scaling_factor + vae.config.shift_factor).sample
            z = enc(x)                                   # v35 reader_latent
            z = enc(dec(z).clamp(-1, 1))                 # v35 Reader35.cycle
            return dec(z).clamp(-1, 1)                   # SD3.5 VAE decoder -> RGB for the SD2.1 reader
        if torch.is_grad_enabled() and image.requires_grad:
            return checkpoint(call, image, use_reentrant=False)
        return call(image)

    def reader_latent(self, image):
        if torch.is_grad_enabled() and image.requires_grad:
            return checkpoint(self.ext.image_latent, image, use_reentrant=False)
        return self.ext.image_latent(image)

    def prepare(self, ids, noise, t, clean_dir):
        with torch.no_grad():
            clean = pixels([clean_dir / image_name(i) for i in ids])
            x0 = (self.vae.encode(clean).latent_dist.mean - self.vae.config.shift_factor) * self.vae.config.scaling_factor
            sigma = self.sigmas[t].cuda()
            s = sigma.view(-1, 1, 1, 1)
            noisy = (1 - s) * x0 + s * noise.cuda()
            texts = [self.rows[i]['text'] for i in ids]
            pe, pp = self.text35(texts)
            tx = self.ext.text(texts)
        return clean, (pe, pp, tx), noisy, sigma

    def objective(self, text, noisy, sigma, t):
        pe, pp, tx = text
        timestep = sigma * 1000
        self.transformer.disable_adapters()
        try:
            with torch.no_grad():
                clean_u, clean_c = self.pair(noisy, timestep, pe, pp)
        finally:
            self.transformer.enable_adapters()
        fp_u, fp_c = self.pair(noisy, timestep, pe, pp)
        P = .5 * (fp_c - clean_c).square().mean() + .5 * (fp_u - clean_u).square().mean()
        paths, stats = [], {}
        mask = t.cuda() <= self.config['semantic_t_max']
        if mask.any():
            s, nz, txm = sigma[mask].view(-1, 1, 1, 1), noisy[mask], tx[mask]
            with torch.no_grad():
                img0 = self.decode(nz - s * (clean_u + CFG * (clean_c - clean_u))[mask])
            img = self.decode(nz - s * (fp_u + CFG * (fp_c - fp_u))[mask])
            for name, path in (('image', self.reader_latent), ('cycle', lambda v: self.reader_latent(self.cycle35_rgb(v)))):
                with torch.no_grad():
                    q0 = self.carrier.coordinates(self.ext.encode_latent(path(img0), text_hidden=txm))
                q = self.carrier.coordinates(self.ext.encode_latent(path(img), text_hidden=txm))
                paths.append(shift_loss(q0, q, self.carrier.signs, self.target))
                stats[f'W_{name}'] = float(paths[-1].detach())
                stats[f'shift_{name}'] = float(((q.detach() - q0) * self.carrier.signs).mean())
                stats[f'r0_{name}'] = float((q0 * self.carrier.signs).mean())
        W = torch.stack(paths).mean() if paths else P.new_zeros(())
        return P + W, {'P': float(P.detach()), 'W': float(W.detach()), 'n_semantic': int(mask.sum()), **stats}

    def sample_tail(self, noise, pe, pp):
        """Native 40-step flow-matching Euler trajectory with CFG; only the last BACKWARD_CALLS calls keep a graph."""
        from diffusers import FlowMatchEulerDiscreteScheduler
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(self.scheduler.config)
        scheduler.set_timesteps(STEPS, device='cuda')
        cut = len(scheduler.timesteps) - BACKWARD_CALLS
        z = noise.float()
        for i, t in enumerate(scheduler.timesteps):
            with torch.set_grad_enabled(i >= cut):
                timestep = t.expand(len(z)).float()
                call = lambda x: torch.cat(self.pair(x, timestep, pe, pp))
                out = checkpoint(call, z, use_reentrant=False) if i >= cut else call(z)
                u, c = out.chunk(2)
                z = scheduler.step(u + CFG * (c - u), t, z).prev_sample
        return z

    def noise(self, picked):
        """Exactly the pipeline's initial noise: one BF16 CUDA draw per image seed."""
        return torch.cat([torch.randn((1, CHANNELS, RES // 8, RES // 8), generator=torch.Generator('cuda').manual_seed(x),
                                      device='cuda', dtype=torch.bfloat16) for x in seeds([self.rows[i] for i in picked])])

    def score(self, rgb, tx):
        return self.carrier.scalar_score(self.ext.encode_latent(self.reader_latent(rgb), text_hidden=tx))

    def native(self, ids, clean, text, reference):
        pe, pp, tx = text
        for start in range(0, len(ids), NATIVE_MICRO):
            picked = ids[start:start + NATIVE_MICRO]
            sl = slice(start, start + len(picked))
            x = rgb8(self.decode(self.sample_tail(self.noise(picked), pe[sl], pp[sl])))
            with torch.no_grad():
                floor = self.score(pixels([reference / image_name(i) for i in picked]), tx[sl]).clamp_min(self.target)
            value = self.score(x, tx[sl])
            Q = self.lpips(x, clean[sl]).reshape(len(picked), -1).mean(1)
            yield Q, (floor - value).clamp_min(0).square(), value, floor

    def gradients(self, ids, noise, t, native, reference, backward, clean_dir):
        clean, text, noisy, sigma = self.prepare(ids, noise, t, clean_dir)
        loss, out = self.objective(text, noisy, sigma, t)
        backward(loss)
        out['O'] = float(loss.detach())
        if not native:
            return out
        gq = [torch.zeros_like(p) for p in self.params]
        gm = [torch.zeros_like(p) for p in self.params]
        lp, scores, floors = [], [], []
        for Q, M, value, floor in self.native(ids, clean, text, reference):
            a = torch.autograd.grad(Q.sum() / len(ids), self.params, retain_graph=True, allow_unused=True)
            b = torch.autograd.grad(M.sum() / len(ids), self.params, allow_unused=True)
            with torch.no_grad():
                for total_q, total_m, x, y in zip(gq, gm, dense(a, self.params), dense(b, self.params)):
                    total_q.add_(x); total_m.add_(y)
            lp += Q.tolist(); scores += value.tolist(); floors += floor.tolist()
        base, (nq, nm) = add_equal_norm(self.params, [gq, gm])
        mean = lambda v: sum(v) / len(v)
        out.update(lpips=mean(lp), score=mean(scores), floor=mean(floors), norm_O=base, norm_Q=nq, norm_M=nm,
                   below_floor=sum(s < f for s, f in zip(scores, floors)))
        return out


# ---------------------------------------------------------------- stages
def clean_images(splits=('train', 'test')):
    pipe = load_pipe()
    identity = model_identity()
    for split in splits:
        generate_set(pipe, split, f'clean_{split}', identity)
    del pipe; gc.collect(); torch.cuda.empty_cache()


def smoke():
    """Before training: sampler parity with the pipeline, objective, k1 and refine mechanics on 8 clean images."""
    from semantic_teacher import numerical_policy
    out = {}
    clean_dir = ROOT / 'images/clean_train'
    ids = list(range(8))
    if not all(valid_image(clean_dir / image_name(i)) for i in ids):
        raise SystemExit('first clean train images missing')
    model = Teacher()
    # 1. own sampler (adapter off) vs the pipeline image of the same seed
    model.transformer.disable_adapters()
    with torch.no_grad():
        pe, pp = model.text35([model.rows[i]['text'] for i in ids[:2]])
        x = model.decode(model.sample_tail(model.noise(ids[:2]), pe, pp))
    model.transformer.enable_adapters()
    ref = pixels([clean_dir / image_name(i) for i in ids[:2]])
    out['sampler_vs_pipeline'] = dict(max_abs=float((x - ref).abs().max()), mean_abs=float((x - ref).abs().mean()),
                                      lpips=float(model.lpips(x.clamp(-1, 1), ref).mean()))
    print('SAMPLER', json.dumps(out['sampler_vs_pipeline']), flush=True)
    # 2. one objective + one native step, timing and memory
    optimizer = torch.optim.AdamW(model.params, lr=1e-4)
    from semantic_teacher_train import checked_teacher_step
    rng = torch.Generator('cpu').manual_seed(0)
    records = []
    for step in range(4):
        batch = ids[(step * BATCH) % 8:(step * BATCH) % 8 + BATCH]
        noise = torch.randn((BATCH, CHANNELS, RES // 8, RES // 8), generator=rng)
        t = torch.tensor([100, 300, 500, 800]) if step < 2 else torch.randint(0, 1000, (BATCH,), generator=rng)
        native = step == 3
        torch.cuda.reset_peak_memory_stats(); began = time.monotonic()
        values = checked_teacher_step(model.named, optimizer, None,
                                      lambda backward: model.gradients(batch, noise, t, native, clean_dir, backward, clean_dir),
                                      None, {})
        values.update(seconds=time.monotonic() - began, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, native=native)
        print('STEP', json.dumps(values), flush=True)
        records.append(values)
    out['steps'] = records
    # 3. the watermark loss alone must reach the trained MMDiT LoRA parameters through both RGB branches
    clean, text, noisy, sigma = model.prepare(ids[:BATCH], torch.randn((BATCH, CHANNELS, RES // 8, RES // 8), generator=rng),
                                              torch.tensor([50, 150, 300, 450]), clean_dir)
    _, stats = model.objective(text, noisy, sigma, torch.tensor([50, 150, 300, 450]))
    pe, pp, tx = text
    s = sigma.view(-1, 1, 1, 1)
    fp_u, fp_c = model.pair(noisy, sigma * 1000, pe, pp)
    img = model.decode(noisy - s * (fp_u + CFG * (fp_c - fp_u)))
    grads = {}
    for name, path in (('image', model.reader_latent), ('cycle', lambda v: model.reader_latent(model.cycle35_rgb(v)))):
        q = model.carrier.coordinates(model.ext.encode_latent(path(img), text_hidden=tx))
        g = torch.autograd.grad((q * model.carrier.signs).mean(), model.params, retain_graph=True, allow_unused=True)
        grads[name] = norm(dense(g, model.params))
    out['watermark_gradient_to_lora'] = grads
    print('WGRAD', json.dumps(grads), flush=True)
    if not all(v > 0 for v in grads.values()):
        raise SystemExit('watermark loss does not reach the MMDiT LoRA parameters')
    write_json(RUN / 'smoke/smoke.json', out)
    print('SMOKE PASSED', flush=True)


def train(stage, out, init=None, reference=None, continue_from=None):
    from semantic_checkpoint import latest_full_checkpoint, restore_training_state, save_training_state, align_loss_log
    from semantic_teacher_train import checked_teacher_step, save_adapter
    spec = STAGES[stage]
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'trained.json').exists():
        print('TRAINED', stage, flush=True)
        return
    clean_dir = ROOT / 'images/clean_train'
    if not (clean_dir / 'image_hashes.json').exists():
        raise SystemExit('clean SD3.5 train images missing')
    model = Teacher(init)
    optimizer = torch.optim.AdamW(model.params, lr=spec['lr'])
    rng = torch.Generator('cpu').manual_seed(model.config['seed'])
    order, offset, start = [], 0, 0
    protocol = {'method': 'structure32_twophase_sd35_teacher_sd21_reader', 'stage': stage,
                'reader': 'frozen SD2.1 Structure32 reader (SD2.1 VAE posterior mean, UNet mid-block, GAP)',
                'w_branches': {'image': 'SD3.5 dec -> SD2.1 reader', 'cycle': 'SD3.5 dec -> SD3.5 VAE-cycle (v35) -> SD3.5 dec -> SD2.1 reader'},
                'calibration': sha256(calibration_path()), **spec, 'target': model.target,
                'continue_from': sha256(continue_from / 'checkpoint.json') if continue_from else None,
                'teacher': read_json(ROOT / 'models/sd35m.json'), 'lora_rank': model.lora.r, 'lora_suffixes': list(LORA_SUFFIX),
                'init': sha256(init / 'adapter_model.safetensors') if init else 'clean SD3.5 Medium',
                'reference': sha256(reference / 'image_hashes.json') if reference else None,
                'clean_train': sha256(clean_dir / 'image_hashes.json'),
                'carrier': sha256(carrier_dir() / 'complete.json'), 'code': sha256(__file__),
                'cfg': CFG, 'steps': STEPS, 'resolution': RES}
    if VERIFIER != 'sd21':
        from reader35 import FEATURE
        protocol.update(verifier=VERIFIER, reader_code=sha256(Path(__file__).with_name('reader35.py')), feature=FEATURE,
                        calibration=sha256(calibration_path()))
    freeze(out / 'protocol.json', protocol)
    saved = latest_full_checkpoint(out)
    if saved:
        state = restore_training_state(saved, model.transformer, optimizer, None, rng, protocol)
        start, order, offset = state['step'], state['order'], state['offset']
        align_loss_log(out / 'losses.jsonl', start, expected_hash=state['loss_prefix_sha256'])
        print('RESUMED', stage, start, flush=True)
    else:
        align_loss_log(out / 'losses.jsonl', 0)
        if continue_from is not None:
            # continue the finished stage: its weights, AdamW moments and data/torch RNG streams
            from semantic_checkpoint import verified_state
            state = verified_state(continue_from)
            with torch.no_grad():
                for name, p in model.named:
                    p.copy_(state['parameters'][name])
            optimizer.load_state_dict(state['optimizer'])
            rng.set_state(state['data_rng']); torch.set_rng_state(state['torch_rng'])
            order, offset = state['order'], state['offset']
            print('CONTINUED FROM', continue_from, state['step'], flush=True)
    total = spec['steps']
    every = 250 if stage == 'k1' else 100
    with (out / 'losses.jsonl').open('a') as log:
        for step in range(start, total):
            if offset + BATCH > len(order):
                order = torch.randperm(len(model.rows), generator=rng).tolist()
                offset = 0
            ids = order[offset:offset + BATCH]
            offset += BATCH
            noise = torch.randn((BATCH, CHANNELS, RES // 8, RES // 8), generator=rng)
            t = torch.randint(0, 1000, (BATCH,), generator=rng)
            native = spec['native'] and (step + 1) % NATIVE_EVERY == 0
            began = time.monotonic(); torch.cuda.reset_peak_memory_stats()
            values = checked_teacher_step(model.named, optimizer, None,
                                          lambda backward: model.gradients(ids, noise, t, native, reference, backward, clean_dir),
                                          out / 'failure.json', {'stage': stage, 'step': step + 1, 'image_indices': ids})
            record = {'step': step + 1, 'seconds': time.monotonic() - began,
                      'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30, **values}
            log.write(json.dumps(record, allow_nan=False) + '\n'); log.flush()
            if (step + 1) % 25 == 0:
                print(json.dumps(record), flush=True)
            write_json(ROOT / 'status.json', {'verifier': VERIFIER, 'stage': stage, 'step': step + 1, 'total': total,
                                              'time': time.time()})
            if (step + 1) % every == 0 or step + 1 == total:
                dest = out / f'checkpoint-{step + 1}'
                save_adapter(model.transformer, dest, model.lora)
                save_training_state(dest, model.transformer, optimizer, None, rng, order, offset, step + 1, protocol)
    save_adapter(model.transformer, out, model.lora)
    write_json(out / 'trained.json', {'stage': stage, 'steps': total, 'adapter_sha256': sha256(out / 'adapter_model.safetensors')})
    print('TRAINED', stage, flush=True)


def merged_transformer(folder):
    """LoRA merged into the base weights (FP32), checked against the adapter forward, saved once."""
    from diffusers import SD3Transformer2DModel
    from peft.tuners.tuners_utils import BaseTunerLayer
    from student import load_adapter
    target = folder / 'merged_transformer'
    proof = folder / 'merge_test.json'
    if proof.exists():
        if read_json(proof)['adapter_sha256'] != sha256(folder / 'adapter_model.safetensors'):
            raise RuntimeError('adapter changed after merge')
        return SD3Transformer2DModel.from_pretrained(str(target), torch_dtype=torch.float32, local_files_only=True)
    model = SD3Transformer2DModel.from_pretrained(str(MODEL), subfolder='transformer', torch_dtype=torch.float32, local_files_only=True).cuda()
    load_adapter(model, folder); model.eval()
    g = torch.Generator('cuda').manual_seed(12345)
    args = dict(hidden_states=torch.randn((1, CHANNELS, 64, 64), generator=g, device='cuda'),
                encoder_hidden_states=torch.randn((1, 333, model.config.joint_attention_dim), generator=g, device='cuda'),
                pooled_projections=torch.randn((1, model.config.pooled_projection_dim), generator=g, device='cuda'),
                timestep=torch.tensor([500.], device='cuda'))
    with torch.no_grad():
        expected = model(**args, return_dict=False)[0]
    for m in model.modules():
        if isinstance(m, BaseTunerLayer):
            m.merge(safe_merge=True)
    state = {k.replace('.base_layer', ''): v for k, v in model.state_dict().items() if 'lora_' not in k}
    del model; gc.collect(); torch.cuda.empty_cache()
    merged = SD3Transformer2DModel.from_pretrained(str(MODEL), subfolder='transformer', torch_dtype=torch.float32, local_files_only=True)
    merged.load_state_dict(state, strict=True); merged.cuda().eval()
    with torch.no_grad():
        actual = merged(**args, return_dict=False)[0]
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    merged.save_pretrained(str(target), safe_serialization=True)
    freeze(proof, {'passed': True, 'atol': 1e-4, 'max_absolute_error': float((actual - expected).abs().max()),
                   'adapter_sha256': sha256(folder / 'adapter_model.safetensors')})
    return merged.cpu()


def generate_teacher(folder, jobs):
    merged = merged_transformer(folder).to(torch.bfloat16)
    pipe = load_pipe(transformer=merged.cuda())
    identity = {'base': model_identity(), 'adapter_sha256': sha256(folder / 'adapter_model.safetensors')}
    for split, label in jobs:
        generate_set(pipe, split, label, identity)
    del pipe, merged; gc.collect(); torch.cuda.empty_cache()


def evaluate(wm='wm_test', name='summary', protocol_stage='refine'):
    import numpy as np
    import lpips
    from semantic_carrier import SemanticCarrier
    from semantic_teacher import extractor
    ext = extractor(SOURCE); carrier = SemanticCarrier.load(SOURCE / 'carrier', 'cuda')
    calibration = read_json(SOURCE / 'teacher_fp/calibration_target.json')
    rows = prompts()['test']
    data = {}
    for label in ('clean_test', wm):
        folder = ROOT / 'images' / label
        q_all = []
        for start in range(0, len(rows), 8):
            files = [folder / image_name(i) for i in range(start, min(start + 8, len(rows)))]
            with torch.no_grad():
                q_all.append(carrier.coordinates(ext.encode_image(pixels(files), [r['text'] for r in rows[start:start + len(files)]])).cpu())
        q = torch.cat(q_all)
        data[label] = dict(q=q, score=(q * carrier.signs.cpu()).mean(-1).numpy())
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    lp, ps = [], []
    for start in range(0, len(rows), 8):
        a = pixels([ROOT / 'images' / wm / image_name(i) for i in range(start, min(start + 8, len(rows)))])
        b = pixels([ROOT / 'images/clean_test' / image_name(i) for i in range(start, min(start + 8, len(rows)))])
        with torch.no_grad():
            lp += net(a, b).flatten().tolist()
        mse = ((a - b) / 2).square().mean((1, 2, 3)).clamp_min(1e-12)
        ps += (10 * torch.log10(1 / mse)).tolist()
    clean, wm_label, wm = data['clean_test']['score'], wm, data[wm]['score']
    thr = calibration['threshold']
    thr35 = float(np.sort(clean)[math.ceil(.99 * len(clean)) - 1])
    signs = carrier.signs.cpu()
    bits = lambda q: float(((q >= 0) == (signs > 0)).float().mean())
    result = dict(
        teacher=protocol_stage, images=wm_label,
        reader='frozen SD2.1 Structure32 reader (carrier ea4aefe8...)', target_T=read_json(ROOT / protocol_stage / 'protocol.json')['target'],
        frozen_sd21_threshold=thr,
        tpr_at_frozen_sd21_threshold=float((wm > thr).mean()), fpr_clean_sd35_at_frozen=float((clean > thr).mean()),
        clean_sd35_1pct_threshold_on_test=thr35, tpr_at_clean_sd35_test_1pct=float((wm > thr35).mean()),
        mean_score=dict(clean=float(clean.mean()), wm=float(wm.mean()), shift=float((wm - clean).mean())),
        per_image_bit_accuracy=dict(clean=bits(data['clean_test']['q']), wm=bits(data[wm_label]['q'])),
        ge24of32=dict(clean=float((((data['clean_test']['q'] >= 0) == (signs > 0)).sum(1) >= 24).float().mean()),
                      wm=float((((data[wm_label]['q'] >= 0) == (signs > 0)).sum(1) >= 24).float().mean())),
        quality=dict(lpips=float(np.mean(lp)), psnr=float(np.mean(ps))),
        reference_sd21_refine600=dict(tpr=0.976, lpips=0.3671, psnr=15.89),
        note='TPR at the clean-SD3.5 1% threshold uses the same 1000 clean test images to set the threshold (optimistic).')
    write_json(ROOT / 'eval' / f'{name}.json', result)
    print('EVAL', json.dumps(result), flush=True)


# ---------------------------------------------------------------- SD3.5 verifier stages (S32_VERIFIER=sd35)
def reader_only():
    from diffusers import AutoencoderKL, SD3Transformer2DModel
    from reader35 import Reader35
    from semantic_teacher import numerical_policy
    numerical_policy()
    net = SD3Transformer2DModel.from_pretrained(str(MODEL), subfolder='transformer', torch_dtype=torch.float32, local_files_only=True).cuda()
    vae = AutoencoderKL.from_pretrained(str(MODEL), subfolder='vae', torch_dtype=torch.float32, local_files_only=True).cuda()
    return Reader35(load_pipe(net, vae), vae, net)


def frozen_images(folder, n):
    hashes = read_json(folder / 'image_hashes.json')
    if len(hashes) != n or any(sha256(folder / r['file_name']) != r['sha256'] for r in hashes):
        raise RuntimeError(f'images changed: {folder}')
    return hashes


def coordinates35(reader, carrier, folder, rows, batch=8):
    out = []
    for start in range(0, len(rows), batch):
        part = rows[start:start + batch]
        with torch.no_grad():
            x = pixels([folder / image_name(start + j) for j in range(len(part))])
            out.append(carrier.coordinates(reader.encode_image(x, [r['text'] for r in part])).cpu())
        if start % 1000 == 0:
            print(f'score {folder.name}: {start + len(part)}/{len(rows)}', flush=True)
    return torch.cat(out)


def reader_check():
    """Truncated forward == full transformer hooked after block MID; gradients reach the pixels; cost per batch."""
    from reader35 import hook_parity, FEATURE
    reader = reader_only()
    rows = prompts()['train'][:2]
    x = pixels([ROOT / 'images/clean_train' / image_name(i) for i in range(2)]).cuda()
    cond = reader.text([r['text'] for r in rows])
    with torch.no_grad():
        z = reader.image_latent(x)
    diff, scale = hook_parity(reader, z, cond)
    torch.cuda.reset_peak_memory_stats(); began = time.monotonic()
    xg = x.clone().requires_grad_(True)
    reader.encode_latent(reader.cycle(reader.image_latent(xg)), text_hidden=cond).square().mean().backward()
    torch.cuda.synchronize()
    result = dict(feature=FEATURE, feature_dim=reader.feature_dim, parity_max_abs=diff, feature_max_abs=scale,
                  pixel_grad_norm=float(xg.grad.norm()), cycle_path_fwd_bwd_seconds_batch2=time.monotonic() - began,
                  peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
    print('READER', json.dumps(result), flush=True)
    if not diff <= 1e-4 * max(1.0, scale) or not result['pixel_grad_norm'] > 0:
        raise SystemExit('reader check failed')
    write_json(RUN / 'reader_check.json', result)


def carrier35():
    """PCA carrier on the clean SD3.5 train images, exactly as the SD2.1 carrier was fitted on clean SD2.1 train images."""
    from semantic_carrier import SemanticCarrier, save_carrier
    from reader35 import FEATURE
    folder = RUN / 'carrier'
    if (folder / 'complete.json').exists():
        SemanticCarrier.load(folder); print('CARRIER EXISTS', flush=True)
        return
    rows = prompts()['train']
    images = ROOT / 'images/clean_train'
    hashes = frozen_images(images, len(rows))
    reader = reader_only()
    fs, cycles = [], []
    for start in range(0, len(rows), 8):
        part = rows[start:start + 8]
        x = pixels([images / image_name(start + j) for j in range(len(part))])
        with torch.no_grad():
            cond = reader.text([r['text'] for r in part])
            z = reader.image_latent(x)
            fs.append(reader.encode_latent(z, text_hidden=cond).cpu())
            cycles.append(reader.encode_latent(reader.cycle(z), text_hidden=cond).cpu())
        if start % 1000 == 0:
            print(f'carrier35: {start + len(part)}/{len(rows)}', flush=True)
    fs, cycles = torch.cat(fs), torch.cat(cycles)
    RUN.mkdir(parents=True, exist_ok=True)
    torch.save({'features': fs, 'cycle_features': cycles}, RUN / 'carrier_features.pt')
    provenance = {'train_prompt_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                  'prompt_file_sha256': sha256(SOURCE / 'prompts.json'), 'image_hashes': hashes,
                  'reference_model': read_json(ROOT / 'models/sd35m.json'), 'probe_timestep': 0,
                  'preprocessing': 'RGB 512x512 /127.5 -1; SD3.5 VAE posterior mean, (mu - shift) * scale; ' + FEATURE,
                  'config_sha256': sha256(SOURCE / 'config.json'), 'reader_code': sha256(Path(__file__).with_name('reader35.py'))}
    save_carrier(folder, fs, cycles, read_json(SOURCE / 'config.json'), provenance)
    key = read_json(folder / 'key.json')
    print('CARRIER', json.dumps({'pcs': key['selected_pc_indices'], 'sigmas': key['sigmas']}), flush=True)


def calib35():
    """Threshold at 1% FPR and sigma on the 5000 clean SD3.5 calibration images (never test); T = threshold + kappa sigma."""
    from report import calibrate
    from semantic_carrier import SemanticCarrier
    path = calibration_path()
    if path.exists():
        print('CALIBRATION EXISTS', read_json(path)['threshold'], flush=True)
        return
    config = read_json(SOURCE / 'config.json')
    rows = prompts()['calibration']
    images = ROOT / 'images/clean_calibration'
    frozen_images(images, len(rows))
    carrier = SemanticCarrier.load(RUN / 'carrier', 'cuda')
    q = coordinates35(reader_only(), carrier, images, rows)
    scores = (q * carrier.signs.cpu()).mean(-1).tolist()
    tau, sigma = calibrate(scores, config['fpr']), statistics.pstdev(scores)
    write_json(RUN / 'scores/clean_calibration.json', [{'file_name': image_name(i), 'score': s} for i, s in enumerate(scores)])
    freeze(path, {'objective': 'threshold_cfg_v1', 'verifier': 'sd35', 'threshold': tau, 'sigma_clean': sigma, 'std_ddof': 0,
                  'n': len(scores), 'target_fpr': config['fpr'], 'comparison': '>= threshold',
                  'empirical_fpr': sum(s >= tau for s in scores) / len(scores),
                  'score_sha256': sha256(RUN / 'scores/clean_calibration.json'),
                  'carrier_sha256': sha256(RUN / 'carrier/complete.json'),
                  'data_source': 'clean SD3.5 calibration split', 'clean_calibration': sha256(images / 'image_hashes.json'),
                  'targets': [{'kappa': k, 'target_score': tau + k * sigma} for k in config['teacher_kappas']],
                  'test_used': False, 'validation_used': False})
    print('CALIBRATION', json.dumps(read_json(path)), flush=True)


def evaluate35(wm='wm_test', name='summary', protocol_stage='refine'):
    import numpy as np
    import lpips
    from report import wilson
    from semantic_carrier import SemanticCarrier
    from reader35 import FEATURE
    carrier = SemanticCarrier.load(RUN / 'carrier', 'cuda')
    calibration = read_json(calibration_path())
    rows = prompts()['test']
    reader = reader_only()
    q = {k: coordinates35(reader, carrier, folder, rows)
         for k, folder in (('clean', ROOT / 'images/clean_test'), ('wm', RUN / 'images' / wm))}
    del reader; gc.collect(); torch.cuda.empty_cache()
    signs = carrier.signs.cpu()
    score = {k: (v * signs).mean(-1) for k, v in q.items()}
    match = {k: ((v >= 0) == (signs > 0)).sum(1) for k, v in q.items()}
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    lp, ps = [], []
    for start in range(0, len(rows), 8):
        a = pixels([RUN / 'images' / wm / image_name(i) for i in range(start, min(start + 8, len(rows)))])
        b = pixels([ROOT / 'images/clean_test' / image_name(i) for i in range(start, min(start + 8, len(rows)))])
        with torch.no_grad():
            lp += net(a, b).flatten().tolist()
        mse = ((a - b) / 2).square().mean((1, 2, 3)).clamp_min(1e-12)
        ps += (10 * torch.log10(1 / mse)).tolist()
    thr, n = calibration['threshold'], len(rows)
    tp, fp = int((score['wm'] >= thr).sum()), int((score['clean'] >= thr).sum())
    result = dict(
        verifier='SD3.5 Medium reader (reader35.py), not SD2.1', feature=FEATURE,
        carrier=sha256(RUN / 'carrier/complete.json'), teacher=str(RUN / protocol_stage), images=wm,
        target_T=read_json(RUN / protocol_stage / 'protocol.json')['target'],
        threshold=thr, threshold_source='1% FPR on 5000 clean SD3.5 calibration images (disjoint from test)',
        tpr=tp / n, tpr_wilson95=wilson(tp, n), fpr_clean_test=fp / n, fpr_wilson95=wilson(fp, n),
        mean_score=dict(clean=float(score['clean'].mean()), wm=float(score['wm'].mean()),
                        shift=float((score['wm'] - score['clean']).mean())),
        per_image_bit_accuracy=dict(clean=float(match['clean'].float().mean() / 32), wm=float(match['wm'].float().mean() / 32)),
        ge24of32=dict(clean=float((match['clean'] >= 24).float().mean()), wm=float((match['wm'] >= 24).float().mean())),
        quality=dict(lpips=float(np.mean(lp)), psnr=float(np.mean(ps))),
        reference_sd21_reader_sd35_teacher=dict(refine600=dict(tpr=0.801, ge24=0.439, lpips=0.450, psnr=13.9),
                                                refine1200=dict(tpr=0.818, ge24=0.466, lpips=0.435, psnr=14.24)))
    write_json(RUN / 'eval' / f'{name}.json', result)
    print('EVAL', json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['clean', 'smoke', 'k1', 'images', 'refine', 'final', 'evaluate',
                                     'refine2', 'final2_test', 'evaluate2', 'final2_train',
                                     'final_test', 'final_train', 'clean_cal', 'reader_check', 'carrier35', 'calib35'])
    a = p.parse_args()
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')
    if a.stage in ('reader_check', 'carrier35', 'calib35') and VERIFIER != 'sd35':
        raise SystemExit(f'{a.stage} needs S32_VERIFIER=sd35')
    k1, refine = RUN / 'k1', RUN / 'refine'
    if a.stage == 'clean':
        clean_images()
    elif a.stage == 'clean_cal':
        clean_images(('calibration',))
    elif a.stage == 'reader_check':
        reader_check()
    elif a.stage == 'carrier35':
        carrier35()
    elif a.stage == 'calib35':
        calib35()
    elif a.stage == 'smoke':
        smoke()
    elif a.stage == 'k1':
        train('k1', k1)
    elif a.stage == 'images':
        generate_teacher(k1, [('train', 'k1_train')])
    elif a.stage == 'refine':
        reference = RUN / 'images/k1_train'
        if not (reference / 'image_hashes.json').exists():
            raise SystemExit('k1 images missing')
        train('refine', refine, init=k1, reference=reference)
    elif a.stage == 'final':
        generate_teacher(refine, [('test', 'wm_test'), ('train', 'wm_train')])
    elif a.stage == 'final_test':
        generate_teacher(refine, [('test', 'wm_test')])
    elif a.stage == 'final_train':
        generate_teacher(refine, [('train', 'wm_train')])
    elif a.stage == 'evaluate' and VERIFIER == 'sd35':
        evaluate35()
    elif a.stage == 'refine2':
        train('refine2', RUN / 'refine2', init=refine, reference=RUN / 'images/k1_train',
              continue_from=refine / f'checkpoint-{STAGES["refine"]["steps"]}')
    elif a.stage == 'final2_test':
        generate_teacher(ROOT / 'refine2', [('test', 'wm2_test')])
    elif a.stage == 'final2_train':
        generate_teacher(ROOT / 'refine2', [('train', 'wm2_train')])
    elif a.stage == 'evaluate2':
        evaluate('wm2_test', 'summary_refine1200', 'refine2')
    else:
        evaluate()
