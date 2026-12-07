"""Stage 4: teacher evaluation, new (level 2) vs old refine600, on identical prompts/seeds.

generate : 1000 test images each for clean SD2.1, new refined, new k1, old refine600.
score    : coordinates under BOTH carriers for every set x attack. The null for every
           attack is the clean SD2.1 image under the SAME attack (same random params).
analyse  : paired keyed shift, per-bit minimum, BA, TPR@1%FPR (n=1 empirical, n=4 Gaussian),
           n99 = images needed for 99% TPR at 1% FPR, paired LPIPS/PSNR.
"""
import argparse
import gc
import shutil
from pathlib import Path

import numpy as np
import torch

from cv2_common import read, write, set_title, VIEW_SPEC

OLD_TEACHER = Path('/var/lib/structure32_teacher_refine600')
OLD_CARRIER = Path('/var/lib/structure32_student12500/runs/structure32/carrier')
SETS = {'clean': 'teacher_clean_test', 'v2': 'teacher_v2_test', 'v2k1': 'teacher_v2k1_test', 'old': 'teacher_old_test'}
ATTACKS = ['none', 'crop0.98', 'crop0.95', 'crop0.9', 'crop0.75', 'rot1', 'rot3', 'rot5', 'rot15', 'rot45', 'flip',
           'drop0.96', 'drop0.9', 'gauss0.025', 'gauss0.05', 'blur15', 'bright0.7', 'resize384']
INSIDE_V = {'none', 'crop0.98', 'crop0.95', 'crop0.9', 'rot1', 'rot3', 'rot5', 'flip'}


def attack(x, name, index):
    """x: (3,H,W) float in [0,1] on CPU. Same params for the same image index in every set."""
    from torchvision.transforms import functional as F, InterpolationMode as I
    if name == 'none':
        return x
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261030 + index)
        h, w = x.shape[-2:]
        if name.startswith('crop'):
            a = float(name[4:]); ch, cw = round(h * a ** .5), round(w * a ** .5)
            top = int(torch.randint(h - ch + 1, ())); left = int(torch.randint(w - cw + 1, ()))
            y = F.resized_crop(x, top, left, ch, cw, [h, w], I.BILINEAR, antialias=True)
        elif name.startswith('rot'):
            d = float(name[3:]); ang = float(torch.empty(()).uniform_(-d, d))
            y = F.rotate(x, ang, interpolation=I.NEAREST, fill=.5)
        elif name == 'flip':
            y = F.hflip(x)
        elif name.startswith('drop'):
            keep = torch.rand((1, h, w)) < float(name[4:]); y = torch.where(keep, x, torch.full_like(x, .5))
        elif name.startswith('gauss'):
            y = (x + torch.randn_like(x) * float(name[5:])).clamp(0, 1)
        elif name == 'blur15':
            y = F.gaussian_blur(x, [15, 15], float(torch.empty(()).uniform_(.1, 2.)))
        elif name.startswith('bright'):
            y = F.adjust_brightness(x, float(name[6:]))
        elif name == 'resize384':
            y = F.resize(F.resize(x, [384, 384], I.BICUBIC, antialias=True), [h, w], I.BICUBIC, antialias=True)
        else:
            raise ValueError(name)
    return (y.clamp(0, 1) * 255).round() / 255          # every attacked image crosses RGB8


def generate(run):
    from semantic_teacher import generate_set, load_native
    from semantic_teacher_train import merge_teacher
    from common import sha256
    assets = read(run / 'assets.json')
    old = run / 'old_refine600'
    if not (old / 'adapter_model.safetensors').exists():          # copy, never write into the protected folder
        old.mkdir(parents=True, exist_ok=True)
        for name in ('adapter_model.safetensors', 'adapter_config.json'):
            shutil.copy2(OLD_TEACHER / name, old / name)
    if sha256(old / 'adapter_model.safetensors') != '2f9fc8d664786acfe50bf7d47c20e037a92e4cc61805524233bd7f15f365a2d8':
        raise RuntimeError('Old refine600 adapter hash mismatch')
    sources = [('clean', assets['teacher_clean']),
               ('v2', merge_teacher(run, run / 'teacher_fp/refined')),
               ('v2k1', merge_teacher(run, run / 'teacher_fp/k1')),
               ('old', merge_teacher(run, old))]
    for key, model in sources:
        pipe = load_native(model)
        generate_set(run, model, 'test', SETS[key], pipe)
        del pipe; gc.collect(); torch.cuda.empty_cache()
    print('GENERATE DONE', flush=True)


def score(run):
    from PIL import Image
    from common import image_name
    from semantic_teacher import extractor
    from semantic_carrier import SemanticCarrier
    rows = read(run / 'prompts.json')['test']; out = run / 'eval'; out.mkdir(exist_ok=True)
    ext = extractor(run)
    carriers = {'new': SemanticCarrier.load(run / 'carrier', 'cuda'), 'old': SemanticCarrier.load(OLD_CARRIER, 'cuda')}
    for key, label in SETS.items():
        folder = run / 'images' / label
        target = out / f'coords_{key}.npz'
        if target.exists():
            continue
        raw = [torch.from_numpy(np.array(Image.open(folder / image_name(i)).convert('RGB'), copy=True)).permute(2, 0, 1).float() / 255
               for i in range(len(rows))]
        result = {}
        for name in ATTACKS:
            coords = {k: [] for k in carriers}
            for start in range(0, len(rows), 8):
                idx = range(start, min(start + 8, len(rows)))
                x = torch.stack([attack(raw[i], name, i) for i in idx]).cuda() * 2 - 1
                with torch.no_grad():
                    f = ext.encode_latent(ext.image_latent(x), text_hidden=ext.text([rows[i]['text'] for i in idx]))
                    for k, car in carriers.items():
                        coords[k].append(car.coordinates(f).cpu())
            for k in carriers:
                result[f'{k}__{name}'] = torch.cat(coords[k]).numpy()
            print(f'score {key} {name}', flush=True)
        np.savez_compressed(target, signs_new=carriers['new'].signs.cpu().numpy(),
                            signs_old=carriers['old'].signs.cpu().numpy(), **result)
    print('SCORE DONE', flush=True)


def quality(run):
    import lpips
    from PIL import Image
    from common import image_name
    out = run / 'eval/quality.json'
    if out.exists():
        return
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    rows = read(run / 'prompts.json')['test']; res = {}
    load = lambda f: torch.from_numpy(np.array(Image.open(f).convert('RGB'), copy=True)).permute(2, 0, 1).float() / 127.5 - 1
    for key in ('v2', 'v2k1', 'old'):
        lp, ps = [], []
        for start in range(0, len(rows), 16):
            idx = range(start, min(start + 16, len(rows)))
            a = torch.stack([load(run / 'images' / SETS[key] / image_name(i)) for i in idx]).cuda()
            b = torch.stack([load(run / 'images' / SETS['clean'] / image_name(i)) for i in idx]).cuda()
            with torch.no_grad():
                lp += net(a, b).flatten().cpu().tolist()
            mse = ((a - b) / 2).square().mean((1, 2, 3)).cpu()
            ps += (10 * torch.log10(1 / mse)).tolist()
        res[key] = {'paired_lpips_vs_clean': float(np.mean(lp)), 'psnr_vs_clean': float(np.mean(ps)), 'n': len(lp)}
    write(out, res); print('QUALITY', res, flush=True)


def fmt_n99(v):
    return '  inf' if v is None else f'{v:5.1f}'


def analyse(run):
    out = run / 'eval'; z = 2.326347874
    data = {k: np.load(out / f'coords_{k}.npz') for k in SETS}
    teachers = {'v2 refined (new carrier)': ('v2', 'new'), 'v2 k1 only (new carrier)': ('v2k1', 'new'),
                'old refine600 (old carrier)': ('old', 'old')}
    table = {}
    for tname, (key, car) in teachers.items():
        s = data[key][f'signs_{car}']; rows = {}
        for name in ATTACKS:
            wm = data[key][f'{car}__{name}'] * s; cl = data['clean'][f'{car}__{name}'] * s
            tw, tc = wm.mean(1), cl.mean(1)
            shift = wm.mean(0) - cl.mean(0)
            thr1 = np.quantile(tc, .99, method='higher')
            thr4 = tc.mean() + z * tc.std() / 2
            g4 = np.concatenate([tw[np.random.default_rng(p).permutation(1000)[:1000].reshape(-1, 4)].mean(1) for p in range(50)])
            d = tw.mean() - tc.mean()
            rows[name] = {'inside_view_family': name in INSIDE_V, 'net_shift': float(d),
                          'per_bit_min': float(shift.min()), 'bits_below_0': int((shift < 0).sum()),
                          'BA': float((wm >= 0).mean()), 'null_mean': float(tc.mean()), 'null_sd': float(tc.std()),
                          'TPR1_n1': float((tw > thr1).mean()), 'TPR1_n4': float((g4 > thr4).mean()),
                          'n99': float(((z * tc.std() + z * tw.std()) / d) ** 2) if d > 0 else None}          # None = undetectable
        table[tname] = rows
    q = read(out / 'quality.json') if (out / 'quality.json').exists() else {}
    write(out / 'summary.json', {'teachers': table, 'quality': q, 'view_spec': VIEW_SPEC,
                                 'null': 'clean SD2.1 test image under the same attack and params'})
    print(f"{'attack':11s} {'inV':3s} | " + " | ".join(f'{t[:22]:22s}' for t in teachers))
    for name in ATTACKS:
        cells = [f"{table[t][name]['net_shift']:5.2f} {table[t][name]['TPR1_n1']*100:5.1f}% {fmt_n99(table[t][name]['n99'])}" for t in teachers]
        print(f"{name:11s} {'y' if name in INSIDE_V else 'n':3s} | " + " | ".join(f'{c:22s}' for c in cells))
    print('cells: net keyed shift (sigma) | TPR@1% n=1 | n99 ;  quality:', q)


if __name__ == '__main__':
    set_title()
    from semantic_teacher import numerical_policy
    numerical_policy()          # before any merge check: cuDNN TF32 defaults to on and breaks the 1e-4 test
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--stage', choices=['generate', 'score', 'quality', 'analyse', 'all'], required=True)
    a = p.parse_args(); run = a.run.resolve()
    for st in (['generate', 'score', 'quality', 'analyse'] if a.stage == 'all' else [a.stage]):
        globals()[st](run)
