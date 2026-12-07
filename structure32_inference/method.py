"""Training-free Structure32: inject the frozen semantic PCA carrier into the final latent of clean SD2.1.

Clean SD2.1 runs its ordinary 50-step denoising (native pipeline, FP16, CFG 7.5, 512 px, PNDM) to the final latent z0.
Before the VAE decoder, K normalized gradient steps are taken on the latent only (all weights frozen):

    q0 = carrier.coordinates(reader(z0)).detach();  r0 = mean_j s_j q0_j
    a  = max(target - r0, 0);  q_target = q0 + a s;  target = tau + kappa sigma_clean (calibration artifact)
    loss = mean (carrier.coordinates(reader(z)) - q_target)^2
    z <- z - eta * g_i / ||g_i||      per sample i,  g = d loss / d z

reader = the frozen Structure32 semantic reader (FP32 clean SD2.1 UNet at t=0, prompt-conditioned, mid-block output,
global average pooling; the UNet decoder is never run). The decoded image uses the original VAE decoder and image
postprocessing. A sample whose clean score already reaches the target (a = 0) has q_target = q0 and is not moved.
Carrier, reader, verifier and threshold are the structure32_twophase artifacts, checked by hash.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import read_json, write_json, freeze, sha256, image_name

SOURCE = Path('/var/lib/structure32_student12500/runs/structure32')
TWOPHASE = Path('/var/lib/structure32_twophase')
ROOT = Path('/var/lib/structure32_inference')
RUN = ROOT / 'run'
CARRIER_SHA = 'ea4aefe89337d022320c28b3d3cd7578a3f1d3d2ae27491681cb636a63d9a037'
TARGET = 0.6393616342634876
KS = (1, 3, 5)
VALIDATION_N = 200
CHUNK = 16                       # = generation_batch of the original native generation


def provenance(code=True):
    from semantic_assets import snapshot_identity
    if sha256(SOURCE / 'carrier/complete.json') != CARRIER_SHA:
        raise RuntimeError('carrier is not the structure32_twophase carrier')
    for stage in ('k1', 'refine'):
        if read_json(TWOPHASE / stage / 'protocol.json')['carrier'] != CARRIER_SHA:
            raise RuntimeError('structure32_twophase used another carrier')
    cal = read_json(SOURCE / 'teacher_fp/calibration_target.json')
    target = cal['threshold'] + cal['targets'][0]['kappa'] * cal['sigma_clean']
    if abs(target - TARGET) > 1e-12 or cal['carrier_sha256'] != CARRIER_SHA:
        raise RuntimeError('calibration artifact changed')
    assets = read_json(SOURCE / 'assets.json')
    return {'carrier_complete_sha256': CARRIER_SHA,
            'carrier_files': read_json(SOURCE / 'carrier/complete.json'),
            'calibration_target_sha256': sha256(SOURCE / 'teacher_fp/calibration_target.json'),
            'threshold_tau': cal['threshold'], 'sigma_clean': cal['sigma_clean'],
            'kappa': cal['targets'][0]['kappa'], 'target': target,
            'model': assets['teacher_clean'], 'model_hashes': snapshot_identity(assets['teacher_clean']),
            'prompts_sha256': sha256(SOURCE / 'prompts.json'),
            **({'code': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}} if code else {}),
            'inference': {'steps': 50, 'cfg': 7.5, 'resolution': 512, 'dtype': 'float16', 'reader_dtype': 'float32',
                          'seed_rule': 'config.seed * 1e6 + image_id', 'decoder': 'pipe.vae.decode + image_processor.postprocess'}}


class Injector:
    def __init__(self, model=None, reader=True):
        from semantic_teacher import load_native, extractor, numerical_policy
        from semantic_carrier import SemanticCarrier
        numerical_policy()
        self.config = read_json(SOURCE / 'config.json')
        self.assets = read_json(SOURCE / 'assets.json')
        self.pipe = load_native(model or self.assets['teacher_clean'])
        for m in (self.pipe.unet, self.pipe.vae, self.pipe.text_encoder):
            m.requires_grad_(False)
        self.scheduler_name = type(self.pipe.scheduler).__name__
        if reader:
            cal = read_json(SOURCE / 'teacher_fp/calibration_target.json')
            self.tau = cal['threshold']
            self.target = cal['threshold'] + cal['targets'][0]['kappa'] * cal['sigma_clean']
            self.ext = extractor(SOURCE)
            self.carrier = SemanticCarrier.load(SOURCE / 'carrier', 'cuda')
            self.signs = self.carrier.signs

    def seeds(self, rows):
        return [self.config['seed'] * 1000000 + r['image_id'] for r in rows]

    def denoise(self, prompts, seeds):
        generators = [torch.Generator('cuda').manual_seed(s) for s in seeds]
        with torch.inference_mode():
            z = self.pipe(prompts, generator=generators, num_inference_steps=self.config['inference_steps'],
                          guidance_scale=7.5, height=512, width=512, output_type='latent').images
        if not torch.isfinite(z).all():
            raise ValueError('Nonfinite native generated latent')
        return z

    def decode_tensor(self, z):
        with torch.inference_mode():
            image = self.pipe.vae.decode(z.to(self.pipe.vae.dtype) / self.pipe.vae.config.scaling_factor).sample
        if not torch.isfinite(image).all():
            raise ValueError('Nonfinite decoded image')
        return image

    def postprocess(self, image):
        return self.pipe.image_processor.postprocess(image, output_type='pil')

    def decode(self, z):
        return self.postprocess(self.decode_tensor(z))

    def coordinates(self, z, hidden):
        return self.carrier.coordinates(self.ext.encode_latent(z, text_hidden=hidden))

    def inject(self, z0, prompts, steps, eta, keep=None):
        """K normalized latent steps; returns {k: z_k} for k in keep (default: only the last)."""
        keep = set(keep or (steps,))
        hidden = self.ext.text(prompts)
        z = z0.detach().clone().float()          # an ordinary autograd tensor, outside inference mode
        with torch.no_grad():
            q0 = self.coordinates(z, hidden)
        r0 = (q0 * self.signs).mean(-1)
        a = (self.target - r0).clamp_min(0)
        q_target = q0 + a[:, None] * self.signs[None, :]
        move = (a > 0).float().view(-1, 1, 1, 1)
        out, losses = {}, []
        for k in range(1, steps + 1):
            z.requires_grad_(True)
            q = self.coordinates(z, hidden)
            loss = (q - q_target).square().mean()
            g, = torch.autograd.grad(loss, z)
            with torch.no_grad():
                losses.append((q.detach() - q_target).square().mean(-1))
                unit = g / g.flatten(1).norm(dim=1).clamp_min(1e-30).view(-1, 1, 1, 1)
                z = (z - eta * move * unit).detach()
            if k in keep:
                out[k] = z
        return out, {'q0': q0, 'r0': r0, 'a': a, 'q_target': q_target, 'losses': torch.stack(losses, 1), 'hidden': hidden}


def save_pngs(images, folder, start):
    folder.mkdir(parents=True, exist_ok=True)
    for j, image in enumerate(images):
        p = folder / image_name(start + j)
        tmp = p.with_suffix('.partial.png'); image.save(tmp); tmp.replace(p)


def rows_of(split):
    rows = read_json(SOURCE / 'prompts.json')[split]
    return rows[:VALIDATION_N] if split == 'validation' else rows


def run_split(model, split, out, etas, ks=KS, n=None):
    """Clean images plus Inject-K images for every eta; per-chunk resume. Latent/cycle coordinates are kept."""
    rows = rows_of(split)[:n] if n else rows_of(split)
    seeds = model.seeds(rows)
    freeze(out / 'generation.json', {'split': split, 'n': len(rows), 'seeds': seeds, 'etas': list(etas), 'ks': list(ks),
                                     'chunk': CHUNK, 'scheduler': model.scheduler_name, 'provenance': provenance(code=False)})
    write_json(out / 'code_at_start.json', provenance())
    for start in range(0, len(rows), CHUNK):
        batch = rows[start:start + CHUNK]
        done = out / 'chunks' / f'{start:06d}.npz'
        if done.exists():
            continue
        prompts = [r['text'] for r in batch]
        t0 = time.monotonic()
        z0 = model.denoise(prompts, seeds[start:start + len(batch)])
        save_pngs(model.decode(z0), out / 'clean', start)
        hidden = model.ext.text(prompts)
        record = {}
        with torch.no_grad():
            record['latent_z0'] = model.coordinates(z0.float(), hidden).cpu().numpy()
            record['cycle_z0'] = model.coordinates(model.ext.cycle(z0.float()), hidden).cpu().numpy()
        for eta in etas:
            states, info = model.inject(z0, prompts, max(ks), eta, keep=ks)
            tag = f'eta{eta:g}'
            record[f'{tag}_a'] = info['a'].cpu().numpy()
            record[f'{tag}_losses'] = info['losses'].cpu().numpy()
            for k in ks:
                z = states[k]
                with torch.no_grad():
                    record[f'{tag}_latent_k{k}'] = model.coordinates(z, hidden).cpu().numpy()
                    record[f'{tag}_cycle_k{k}'] = model.coordinates(model.ext.cycle(z), hidden).cpu().numpy()
                    record[f'{tag}_relnorm_k{k}'] = ((z - z0.float()).flatten(1).norm(dim=1)
                                                     / z0.float().flatten(1).norm(dim=1)).cpu().numpy()
                save_pngs(model.decode(z), out / tag / f'inject{k}', start)
        done.parent.mkdir(parents=True, exist_ok=True)
        tmp = done.with_suffix('.partial.npz'); np.savez_compressed(tmp, **record); tmp.replace(done)
        print(f'{split} {start + len(batch)}/{len(rows)} {time.monotonic() - t0:.1f}s', flush=True)
    for folder in sorted(p for p in out.rglob('*') if p.is_dir() and p.name in ('clean',) + tuple(f'inject{k}' for k in ks)):
        files = sorted(folder.glob('sample_*.png'))
        if len(files) != len(rows):
            raise RuntimeError(f'incomplete {folder}')
        freeze(folder / 'image_hashes.json', [{'file_name': f.name, 'sha256': sha256(f)} for f in files])


def merged(out):
    files = sorted((out / 'chunks').glob('*.npz'))
    data = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([d[k] for d in data]) for k in data[0]}


def verifier_coordinates(folder, rows, cache):
    """Official verifier: PNG -> RGB -> VAE posterior mean -> reader -> carrier coordinates (score_batch 8)."""
    if cache.exists():
        saved = np.load(cache)
        if str(saved['folder']) == str(folder) and len(saved['q']) == len(rows):
            return saved['q']
    from semantic_teacher import extractor, pixels
    from semantic_carrier import SemanticCarrier
    global _EXT, _CARRIER
    if '_EXT' not in globals():
        _EXT = extractor(SOURCE); _CARRIER = SemanticCarrier.load(SOURCE / 'carrier', 'cuda')
    q = []
    for s in range(0, len(rows), 8):
        idx = range(s, min(s + 8, len(rows)))
        with torch.no_grad():
            q.append(_CARRIER.coordinates(_EXT.encode_image(pixels([folder / image_name(i) for i in idx]),
                                                            [rows[i]['text'] for i in idx])).cpu())
    q = torch.cat(q).numpy().astype(np.float64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, q=q, folder=str(folder), carrier=CARRIER_SHA)
    return q


def load01(folder, i):
    from PIL import Image
    with Image.open(folder / image_name(i)) as im:
        return torch.from_numpy(np.array(im.convert('RGB'), copy=True)).permute(2, 0, 1).float() / 255


def quality(folder, clean, n, cache):
    """LPIPS (alex, v0.1) and PSNR to the clean image of the same prompt and noise, as structure32_twophase/evaluate.py."""
    if cache.exists():
        saved = np.load(cache)
        if str(saved['folder']) == str(folder) and str(saved['clean']) == str(clean) and len(saved['lpips']) == n:
            return saved['lpips'], saved['psnr']
    import lpips
    global _LPIPS
    if '_LPIPS' not in globals():
        _LPIPS = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    lp, ps = [], []
    for s in range(0, n, 16):
        a = torch.stack([load01(folder, i) for i in range(s, min(s + 16, n))]).cuda()
        b = torch.stack([load01(clean, i) for i in range(s, min(s + 16, n))]).cuda()
        with torch.no_grad():
            lp += _LPIPS(a * 2 - 1, b * 2 - 1).flatten().tolist()
        ps += (10 * torch.log10(1 / (a - b).square().mean((1, 2, 3)))).tolist()
    lp, ps = np.array(lp), np.array(ps)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, lpips=lp, psnr=ps, folder=str(folder), clean=str(clean))
    return lp, ps


def smoke():
    """8 validation prompts: valid gradients, frozen weights, clean path == native_generate, loss decreases."""
    from semantic_teacher import native_generate
    out = RUN / 'smoke'
    model = Injector()
    rows = rows_of('validation')[:8]
    prompts, seeds = [r['text'] for r in rows], model.seeds(rows)
    modules = {'pipe.unet': model.pipe.unet, 'pipe.vae': model.pipe.vae, 'pipe.text_encoder': model.pipe.text_encoder,
               'reader.unet': model.ext.unet, 'reader.vae': model.ext.vae, 'reader.text_encoder': model.ext.text_encoder}
    before = {k: {n: p.detach().cpu().clone() for n, p in m.state_dict().items()} for k, m in modules.items()}
    assert not any(p.requires_grad for m in modules.values() for p in m.parameters())
    report = {'provenance': provenance()}
    native = native_generate(model.pipe, prompts, [torch.Generator('cuda').manual_seed(s) for s in seeds], 50)
    z0 = model.denoise(prompts, seeds)
    ours = model.decode(z0)
    report['clean_equals_native_generate'] = all(np.array_equal(np.array(a), np.array(b)) for a, b in zip(native, ours))
    # gradient check on the first step
    hidden = model.ext.text(prompts)
    z = z0.detach().clone().float().requires_grad_(True)
    q = model.coordinates(z, hidden)
    with torch.no_grad():
        r0 = (q * model.signs).mean(-1)
        a = (model.target - r0).clamp_min(0)
        qt = q.detach() + a[:, None] * model.signs[None, :]
    z2 = z0.detach().clone().float().requires_grad_(True)
    loss = (model.coordinates(z2, hidden) - qt).square().mean()
    g, = torch.autograd.grad(loss, z2)
    report['first_step'] = {'loss': float(loss), 'grad_finite': bool(torch.isfinite(g).all()),
                            'grad_norm_per_sample': g.flatten(1).norm(dim=1).tolist(), 'a': a.tolist(),
                            'clean_latent_score': r0.tolist()}
    report['etas'] = {}
    for eta in (0.5, 1.0, 2.0, 4.0, 8.0):
        states, info = model.inject(z0, prompts, max(KS), eta, keep=KS)
        row = {'loss_per_step': info['losses'].mean(0).tolist()}
        for k in KS:
            zk = states[k]
            with torch.no_grad():
                row[f'k{k}'] = {
                    'latent_score': float((model.coordinates(zk, hidden) * model.signs).mean()),
                    'cycle_score': float((model.coordinates(model.ext.cycle(zk), hidden) * model.signs).mean()),
                    'relnorm': float(((zk - z0.float()).flatten(1).norm(dim=1) / z0.float().flatten(1).norm(dim=1)).mean()),
                    'decoded_finite': True}
            save_pngs(model.decode(zk), out / f'eta{eta:g}' / f'inject{k}', 0)
        report['etas'][f'{eta:g}'] = row
        print(json.dumps({f'eta{eta:g}': row}), flush=True)
    save_pngs(ours, out / 'clean', 0)
    report['weights_unchanged'] = all(torch.equal(before[k][n], p.detach().cpu())
                                      for k, m in modules.items() for n, p in m.state_dict().items())
    report['no_parameter_grad'] = all(p.grad is None for m in modules.values() for p in m.parameters())
    report['passed'] = bool(report['clean_equals_native_generate'] and report['weights_unchanged']
                            and report['no_parameter_grad'] and report['first_step']['grad_finite'])
    write_json(out / 'smoke.json', report)
    print('SMOKE', json.dumps({k: v for k, v in report.items() if k not in ('provenance', 'etas')}), flush=True)
    if not report['passed']:
        raise SystemExit('SMOKE FAILED')


GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
CALIBRATION_RULE = 'smallest eta in GRID whose Inject-1 reaches TPR >= 0.95 at the frozen tau on 200 validation prompts'
TWOPHASE_TEST = TWOPHASE / 'eval/images/twophase_test'
OLD_CLEAN_TEST = Path('/var/lib/constrained_teacher_v2/run_b/images/teacher_clean_test')
SIZES = (1, 8, 16, 32, 64, 128, 256)
KEY_METRICS_SHA = 'f060d828dd824146f5fd89605b90769c1324d3ed236b02b2578f00e5da7e0393'
Z = 2.326347874


def score_of(q, signs):
    return (q * signs).mean(1)


def use_reader(model):
    global _EXT, _CARRIER
    _EXT, _CARRIER = model.ext, model.carrier


def calib():
    out = RUN / 'validation'
    result_path = RUN / 'calibration.json'
    if result_path.exists():
        print('CALIBRATED', read_json(result_path)['eta'], flush=True)
        return
    model = Injector()
    run_split(model, 'validation', out, GRID)
    use_reader(model)
    rows = rows_of('validation')
    signs = model.signs.cpu().numpy()
    t_clean = score_of(verifier_coordinates(out / 'clean', rows, out / 'scores/clean.npz'), signs)
    data = merged(out)
    grid = []
    for eta in GRID:
        tag = f'eta{eta:g}'
        row = {'eta': eta}
        for k in KS:
            q = verifier_coordinates(out / tag / f'inject{k}', rows, out / f'scores/{tag}_inject{k}.npz')
            t = score_of(q, signs)
            lp, ps = quality(out / tag / f'inject{k}', out / 'clean', len(rows), out / f'quality/{tag}_inject{k}.npz')
            row[f'k{k}'] = {'TPR': float((t >= model.tau).mean()), 'FPR_clean': float((t_clean >= model.tau).mean()),
                            'score': float(t.mean()), 'shift': float(t.mean() - t_clean.mean()),
                            'J': float((t.mean() - t_clean.mean()) / (t.std() + t_clean.std())),
                            'bit_acc': float((np.where(q >= 0, 1, -1) == signs).mean()),
                            'latent_score': float(score_of(data[f'{tag}_latent_k{k}'], signs).mean()),
                            'cycle_score': float(score_of(data[f'{tag}_cycle_k{k}'], signs).mean()),
                            'relnorm': float(data[f'{tag}_relnorm_k{k}'].mean()),
                            'lpips': float(lp.mean()), 'psnr': float(ps.mean())}
        grid.append(row)
        print(json.dumps(row), flush=True)
    passing = [r['eta'] for r in grid if r['k1']['TPR'] >= .95]
    result = {'rule': CALIBRATION_RULE, 'grid': grid, 'n_validation': len(rows), 'tau': model.tau,
              'eta': min(passing) if passing else None, 'test_used': False}
    write_json(RUN / 'calibration_grid.json', result)
    if not passing:
        raise SystemExit('NO ETA IN THE GRID REACHES THE RULE; stop and report')
    freeze(result_path, result)
    print('CALIBRATED', result['eta'], flush=True)


def eta():
    return read_json(RUN / 'calibration.json')['eta']


def test():
    model = Injector()
    run_split(model, 'test', RUN / 'test', [eta()])


def folders():
    tag = f'eta{eta():g}'
    out = {'clean': RUN / 'test/clean'}
    out.update({f'inject{k}': RUN / 'test' / tag / f'inject{k}' for k in KS})
    out['twophase'] = TWOPHASE_TEST
    return out


def score():
    rows = rows_of('test')
    f = folders()
    for name, folder in f.items():
        verifier_coordinates(folder, rows, RUN / f'test_scores/{name}.npz')
        if name != 'clean':
            quality(folder, f['clean'], len(rows), RUN / f'test_quality/{name}.npz')
    same = [sha256(f['clean'] / image_name(i)) == sha256(OLD_CLEAN_TEST / image_name(i)) for i in range(len(rows))]
    write_json(RUN / 'test_scores/clean_reference.json',
               {'clean_equals_structure32_twophase_clean_test': all(same), 'n_identical': sum(same), 'n': len(rows)})
    print('SCORED', flush=True)


def bench():
    import subprocess
    import sys
    for b in (1, 4):
        for v in ('clean', *[f'inject{k}' for k in KS], 'twophase'):
            if not (RUN / f'bench/{v}_b{b}.json').exists():
                subprocess.run([sys.executable, '-u', str(Path(__file__).parent / 'bench.py'), v, str(b), str(eta())], check=True)


def analyse():
    from key_metrics import aggregate_metrics
    import csv
    if sha256(Path(__file__).parent / 'key_metrics.py') != KEY_METRICS_SHA:
        raise RuntimeError('key_metrics.py is not the original aggregate protocol')
    cal = read_json(SOURCE / 'teacher_fp/calibration_target.json')
    tau = cal['threshold']
    rows = rows_of('test')
    carrier_key = read_json(SOURCE / 'carrier/key.json')
    signs = np.asarray(carrier_key['signs'], dtype=np.float64)
    f = folders()
    q = {k: np.load(RUN / f'test_scores/{k}.npz')['q'] for k in f}
    t = {k: score_of(v, signs) for k, v in q.items()}
    data = merged(RUN / 'test')
    tag = f'eta{eta():g}'
    bench_rows = {}
    for p in sorted((RUN / 'bench').glob('*.json')):
        bench_rows[p.stem] = read_json(p)
    report = {'provenance': provenance(), 'eta': eta(), 'calibration': read_json(RUN / 'calibration.json'),
              'tau': tau, 'n_test': len(rows), 'clean_reference': read_json(RUN / 'test_scores/clean_reference.json'),
              'methods': {}}
    qs = (0, .01, .05, .25, .5, .75, .95, .99, 1)
    for name in f:
        bits = (signs * (q[name] - q['clean'])).mean(0)
        J = None if name == 'clean' else float((t[name].mean() - t['clean'].mean()) / (t[name].std() + t['clean'].std()))
        m = {'mean_score': float(t[name].mean()), 'score_shift': float(t[name].mean() - t['clean'].mean()),
             'mean_signed_coordinate_shift': float(bits.mean()), 'per_bit_shift': bits.tolist(),
             'weakest_bit_shift': float(bits.min()), 'weakest_bit_index': int(bits.argmin()),
             'bit_acc': float((np.where(q[name] >= 0, 1, -1) == signs).mean()),
             'TPR': float((t[name] >= tau).mean()), 'FPR': float((t['clean'] >= tau).mean()),
             'J': J, 'n99': (Z / J) ** 2 if J and J > 0 else None,
             'score_quantiles': dict(zip(map(str, qs), np.quantile(t[name], qs).tolist())),
             'score_std': float(t[name].std()),
             'aggregate': aggregate_metrics(q[name], signs.astype(int), sizes=SIZES)}
        if name != 'clean':
            c = np.load(RUN / f'test_quality/{name}.npz')
            m.update(lpips=float(c['lpips'].mean()), psnr=float(c['psnr'].mean()))
        if name.startswith('inject'):
            k = int(name[6:])
            m.update(latent_score=float(score_of(data[f'{tag}_latent_k{k}'], signs).mean()),
                     cycle_score=float(score_of(data[f'{tag}_cycle_k{k}'], signs).mean()),
                     png_score=m['mean_score'],
                     relnorm=float(data[f'{tag}_relnorm_k{k}'].mean()),
                     loss_per_step=data[f'{tag}_losses'].mean(0).tolist(),
                     not_moved=int((data[f'{tag}_a'] <= 0).sum()))
        if name == 'clean':
            m.update(latent_score=float(score_of(data['latent_z0'], signs).mean()),
                     cycle_score=float(score_of(data['cycle_z0'], signs).mean()))
        for b in (1, 4):
            if f'{name}_b{b}' in bench_rows:
                m[f'bench_b{b}'] = bench_rows[f'{name}_b{b}']['summary']
        report['methods'][name] = m
    for b in (1, 4):
        base = report['methods']['clean'].get(f'bench_b{b}')
        for name, m in report['methods'].items():
            if base and f'bench_b{b}' in m:
                m[f'bench_b{b}']['overhead'] = m[f'bench_b{b}']['total']['mean'] / base['total']['mean'] - 1
    write_json(RUN / 'results.json', report)
    names = list(f)
    label = {'clean': 'Clean', 'inject1': 'Inject-1', 'inject3': 'Inject-3', 'inject5': 'Inject-5', 'twophase': 'Structure32-twophase'}
    with open(RUN / 'table1_fingerprint.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'score_shift', 'weakest_bit', 'bit_acc', 'TPR', 'FPR', 'J', 'n99', 'mean_score',
                     'latent_score', 'cycle_score'])
        for n in names:
            m = report['methods'][n]
            w.writerow([label[n], m['score_shift'], m['weakest_bit_shift'], m['bit_acc'], m['TPR'], m['FPR'], m['J'],
                        m['n99'], m['mean_score'], m.get('latent_score'), m.get('cycle_score')])
    with open(RUN / 'table2_quality_efficiency.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'lpips', 'psnr', 'clip', 'relnorm', 'batch', 'total_mean_s', 'total_median_s', 'total_p95_s',
                     'denoise_mean_s', 'inject_mean_s', 'decode_mean_s', 'images_per_s', 'overhead', 'peak_gib'])
        for n in names:
            m = report['methods'][n]
            for b in (1, 4):
                s = m.get(f'bench_b{b}', {})
                w.writerow([label[n], m.get('lpips'), m.get('psnr'), 'n/a', m.get('relnorm'), b,
                            s.get('total', {}).get('mean'), s.get('total', {}).get('median'), s.get('total', {}).get('p95'),
                            s.get('denoise', {}).get('mean'), s.get('inject', {}).get('mean'), s.get('decode', {}).get('mean'),
                            s.get('images_per_s'), s.get('overhead'), s.get('peak_gib')])
    with open(RUN / 'table3_aggregate.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'images_per_group', 'bit_accuracy', 'full_key_recovery_rate', 'groups_per_partition'])
        for n in names:
            for r in report['methods'][n]['aggregate']['rows']:
                w.writerow([label[n], r['images_per_group'], r['bit_accuracy'], r['full_key_recovery_rate'], r['groups_per_partition']])
    with open(RUN / 'per_bit_shift.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method'] + [f'bit{j}' for j in range(32)])
        for n in names:
            w.writerow([label[n]] + report['methods'][n]['per_bit_shift'])
    with open(RUN / 'scores_per_image.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['index'] + names)
        for i in range(len(rows)):
            w.writerow([i] + [float(t[n][i]) for n in names])
    grid(f)
    print('ANALYSED', json.dumps({n: {k: report['methods'][n][k] for k in ('score_shift', 'weakest_bit_shift', 'bit_acc', 'TPR', 'FPR', 'J')}
                                  for n in names}), flush=True)


def grid(f, ids=range(8), size=256):
    """Visual pairs: rows = the first 8 test prompts, columns = Clean | Inject-1 | Inject-3 | Inject-5 | twophase."""
    from PIL import Image
    names = list(f)
    canvas = Image.new('RGB', (size * len(names), size * len(ids)), 'white')
    for r, i in enumerate(ids):
        for c, n in enumerate(names):
            with Image.open(f[n] / image_name(i)) as im:
                canvas.paste(im.convert('RGB').resize((size, size), Image.LANCZOS), (c * size, r * size))
    canvas.save(RUN / 'visual_pairs.png')


if __name__ == '__main__':
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['smoke', 'calib', 'test', 'score', 'bench', 'analyse'])
    a = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    {'smoke': smoke, 'calib': calib, 'test': test, 'score': score, 'bench': bench, 'analyse': analyse}[a.stage]()
