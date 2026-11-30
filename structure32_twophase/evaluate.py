"""Does the coefficient-free two-phase teacher keep the effectiveness of refine600?

Same carrier, prompts, seeds and attacks; null = clean SD2.1 under the same attack.
Non-inferiority rule, fixed before training. A variant passes only if ALL hold
(one-sided 95% paired bootstrap; intersection-union, so no multiplicity correction):

    LPIPS to clean      upper bound of (new - old)      <= +0.01
    PSNR to clean       lower bound of (new - old)      >= -0.30 dB
    detection           lower bound of J_new - 0.9 J_old >= 0  under each of the 18 conditions,
                        J = net shift / (sd_null + sd_marked), n99 = (z / J)^2
    weakest bit         clean condition: new >= old - 0.05 sigma

Evaluated on the 1000 test prompts only. Validation existed to choose between several variants
without looking at test; with one candidate fixed in advance nothing is chosen, so the rule
above is applied once, on test. (Changed before any evaluation number of this teacher existed.)
"""
import argparse
import gc
import shutil
from pathlib import Path

import numpy as np
import torch

from attacks import ATTACKS, attack
from common import read_json, write_json, sha256, image_name

PROTECTED = Path('/var/lib/structure32_teacher_refine600')
REFINE600 = '2f9fc8d664786acfe50bf7d47c20e037a92e4cc61805524233bd7f15f365a2d8'
# clean and refine600 test images on this server are byte-identical to the original run on .21
PREVIOUS = Path('/var/lib/constrained_teacher_v2/run_b')
CANDIDATES, KEYS = ('twophase',), ('clean', 'old', 'twophase')
BOOT, Z = 10000, 2.326347874
SPLITS = ('test',)


def prepare(root, inputs, n=None):
    run = root / 'eval'
    run.mkdir(parents=True, exist_ok=True)
    source = Path(inputs['source_run'])
    for name in ('assets.json', 'config.json'):
        if not (run / name).exists():
            shutil.copy2(source / name, run / name)
    prompts = read_json(source / 'prompts.json')
    if n:
        prompts = {k: v[:n] for k, v in prompts.items()}
    write_json(run / 'prompts.json', prompts)
    old = run / 'refine600'
    old.mkdir(exist_ok=True)
    for name in ('adapter_model.safetensors', 'adapter_config.json'):
        if not (old / name).exists():
            shutil.copy2(PROTECTED / name, old / name)         # the protected folder is only read
    if sha256(old / 'adapter_model.safetensors') != REFINE600:
        raise RuntimeError('refine600 hash mismatch')
    return run


def generate(run, inputs, folders):
    from semantic_teacher import generate_set, load_native
    from semantic_teacher_train import merge_teacher
    models = {k: merge_teacher(run, folders[k]) for k in CANDIDATES}   # clean/refine600 test images are reused
    for key, model in models.items():
        pipe = load_native(model)
        for split in SPLITS:
            if split == 'test' and key in ('clean', 'old'):
                continue
            generate_set(run, model, split, f'{key}_{split}', pipe)
        del pipe; gc.collect(); torch.cuda.empty_cache()


def folder_of(run, key, split):
    if split == 'test' and key in ('clean', 'old'):
        return PREVIOUS / f'images/teacher_{key}_test'
    return run / f'images/{key}_{split}'


def load(folder, i):
    from PIL import Image
    with Image.open(folder / image_name(i)) as im:
        return torch.from_numpy(np.array(im.convert('RGB'), copy=True)).permute(2, 0, 1).float() / 255


def score(run, inputs):
    import lpips
    from semantic_teacher import extractor
    from semantic_carrier import SemanticCarrier
    ext = extractor(run)
    carrier = SemanticCarrier.load(Path(inputs['source_run']) / 'carrier', 'cuda')
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    prompts = read_json(run / 'prompts.json')
    for split in SPLITS:
        rows = prompts[split]; n = len(rows)
        clean = [load(folder_of(run, 'clean', split), i) for i in range(n)]
        for key in KEYS:
            target = run / f'scores_{split}_{key}.npz'
            if target.exists():
                continue
            raw = clean if key == 'clean' else [load(folder_of(run, key, split), i) for i in range(n)]
            out = {'signs': carrier.signs.cpu().numpy()}
            if key != 'clean':
                lp, ps = [], []
                for s in range(0, n, 16):
                    a, b = torch.stack(raw[s:s + 16]).cuda(), torch.stack(clean[s:s + 16]).cuda()
                    with torch.no_grad():
                        lp += net(a * 2 - 1, b * 2 - 1).flatten().tolist()
                    ps += (10 * torch.log10(1 / (a - b).square().mean((1, 2, 3)))).tolist()
                out.update(lpips=np.array(lp), psnr=np.array(ps))
            if split == 'test' and key in ('clean', 'old'):
                cached = np.load(PREVIOUS / f'eval/coords_{key}.npz')
                out.update({name: cached[f'old__{name}'][:n] for name in ATTACKS})
            else:
                for name in ATTACKS:
                    coords = []
                    for s in range(0, n, 8):
                        idx = range(s, min(s + 8, n))
                        x = torch.stack([attack(raw[i], name, i) for i in idx]).cuda() * 2 - 1
                        with torch.no_grad():
                            f = ext.encode_latent(ext.image_latent(x), text_hidden=ext.text([rows[i]['text'] for i in idx]))
                            coords.append(carrier.coordinates(f).cpu())
                    out[name] = torch.cat(coords).numpy()
                    print(f'score {split} {key} {name}', flush=True)
            np.savez_compressed(target, **out)


def efficiency(wm, null):
    return (wm.mean(-1) - null.mean(-1)) / (wm.std(-1) + null.std(-1))


def crossfit_tpr(wm, null):
    half, hits = np.arange(len(wm)) % 2, []
    for k in (0, 1):
        hits += (wm[half == k] > np.quantile(null[half != k], .99, method='higher')).tolist()
    return float(np.mean(hits))


def analyse(run):
    report = {'rule': __doc__}
    for split in SPLITS:
        data = {k: np.load(run / f'scores_{split}_{k}.npz') for k in KEYS}
        s = data['clean']['signs']
        n = len(data['clean']['none'])
        index = np.random.default_rng(20261123).integers(0, n, (BOOT, n))
        conditions, checks = {}, {k: {} for k in CANDIDATES}
        for name in ATTACKS:
            q = {k: data[k][name] * s for k in KEYS}
            t = {k: q[k].mean(1) for k in KEYS}
            conditions[name] = row = {}
            boot = {}
            for key in ('old', *CANDIDATES):
                j = float(efficiency(t[key], t['clean']))
                row[key] = {'shift': float(t[key].mean() - t['clean'].mean()),
                            'bit_min': float((q[key] - q['clean']).mean(0).min()),
                            'J': j, 'n99': (Z / j) ** 2 if j > 0 else None,
                            'TPR': crossfit_tpr(t[key], t['clean'])}
                boot[key] = efficiency(t[key][index], t['clean'][index])
            for key in CANDIDATES:
                bound = float(np.percentile(boot[key] - .9 * boot['old'], 5))
                row[key]['J_margin_lower'] = bound
                checks[key][f'detection:{name}'] = bound >= 0
        quality = {'old': {m: float(data['old'][m].mean()) for m in ('lpips', 'psnr')}}
        for key in CANDIDATES:
            dl, dp = data[key]['lpips'] - data['old']['lpips'], data[key]['psnr'] - data['old']['psnr']
            upper, lower = float(np.percentile(dl[index].mean(1), 95)), float(np.percentile(dp[index].mean(1), 5))
            quality[key] = {m: float(data[key][m].mean()) for m in ('lpips', 'psnr')}
            quality[key].update(lpips_diff_upper=upper, psnr_diff_lower=lower)
            checks[key]['lpips'] = upper <= .01
            checks[key]['psnr'] = lower >= -.30
            checks[key]['weakest_bit'] = conditions['none'][key]['bit_min'] >= conditions['none']['old']['bit_min'] - .05
        result = {k: {'passed': all(v.values()), 'failed': [c for c, ok in v.items() if not ok]}
                  for k, v in checks.items()}
        report[split] = {'quality': quality, 'conditions': conditions, 'result': result}
        print(f'== {split}', quality)
        for name, row in conditions.items():
            print(f'{name:11s} ' + ' | '.join(
                f"{k} d={v['shift']:.3f} min={v['bit_min']:.3f} J={v['J']:.3f} TPR={100 * v['TPR']:.1f}" for k, v in row.items()))
        print(result, flush=True)
    report['verdict'] = ('coefficient-free two-phase keeps the effectiveness of refine600'
                         if report['test']['result']['twophase']['passed'] else 'does NOT pass; keep refine600')
    write_json(run / 'summary.json', report)
    print('VERDICT', report['verdict'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('/var/lib/structure32_student12500/runs/structure32'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--smoke', type=Path, help='whole path on 8 prompts with this adapter as the candidate')
    a = p.parse_args()
    from semantic_teacher import numerical_policy
    numerical_policy()                                          # before any merge check
    inputs = {'source_run': str(a.source)}
    root = a.root / 'smoke_eval' if a.smoke else a.root
    run = prepare(root, inputs, 8 if a.smoke else None)
    if a.smoke:
        folders = {}
        for key in CANDIDATES:
            folders[key] = root / key
            folders[key].mkdir(parents=True, exist_ok=True)
            for name in ('adapter_model.safetensors', 'adapter_config.json'):
                shutil.copy2(a.smoke / name, folders[key] / name)
    else:
        folders = {key: root / 'refine' for key in CANDIDATES}
        for key in CANDIDATES:
            if not (folders[key] / 'trained.json').exists():
                raise RuntimeError(f'{key} is not trained')
    generate(run, inputs, folders)
    score(run, inputs)
    analyse(run)
    print('EVALUATION DONE', flush=True)
