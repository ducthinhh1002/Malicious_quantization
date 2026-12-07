"""Stage 5: new teachers vs old refine600 at EQUAL paired LPIPS (no training).

calibrate : on the first N validation prompts (never used in training or test), scale the
            LoRA of each new teacher by alpha until its paired LPIPS vs clean SD2.1 equals
            that of the old refine600 on the same prompts/seeds.
test      : alpha is frozen, then 1000 test images per scaled teacher, scored exactly as
            in evaluate.py.
analyse   : each teacher on its own carrier, null = clean SD2.1 under the same attack.

Decision rule, fixed before any test number of the scaled teachers was seen:
  * the comparison is valid only if |LPIPS_new - LPIPS_old| <= 0.01 on test;
  * efficiency J = net shift / (sd_null + sd_marked), so n99 = (z / J)^2;
  * new is better (worse) under an attack only if the Bonferroni 95% paired-bootstrap
    interval of J_new - J_old over the 18 attacks is above (below) 0.
"""
import argparse
import gc
import shutil
from pathlib import Path

import numpy as np
import torch

import evaluate
from cv2_common import read, write, set_title

TEACHERS = {'v2eq': 'teacher_fp/refined', 'v2k1eq': 'teacher_fp/k1'}
N_VAL, TOL, TEST_TOL, MAX_PROBES, BOOT = 300, 0.005, 0.01, 10, 10000
Z = 2.326347874


def load_images(files):
    from PIL import Image
    x = [torch.from_numpy(np.array(Image.open(f).convert('RGB'), copy=True)) for f in files]
    return torch.stack(x).permute(0, 3, 1, 2).float() / 127.5 - 1


def paired(net, marked, clean):
    """Per-image LPIPS and PSNR; inputs are CPU tensors in [-1,1]."""
    lp, ps = [], []
    for s in range(0, len(marked), 16):
        a, b = marked[s:s + 16].cuda(), clean[s:s + 16].cuda()
        with torch.no_grad():
            lp += net(a, b).flatten().cpu().tolist()
        ps += (10 * torch.log10(1 / ((a - b) / 2).square().mean((1, 2, 3)))).cpu().tolist()
    return np.array(lp), np.array(ps)


def scaled_adapter(source, dest, alpha):
    from safetensors.torch import load_file, save_file
    dest.mkdir(parents=True, exist_ok=True)
    state = load_file(str(source / 'adapter_model.safetensors'))
    if not any('lora_B' in k for k in state):
        raise RuntimeError('No lora_B tensors to scale')
    # The LoRA output is linear in B, so this is exactly strength alpha.
    out = {k: (v * alpha if 'lora_B' in k else v).contiguous() for k, v in state.items()}
    save_file(out, str(dest / 'adapter_model.safetensors'))
    shutil.copy2(source / 'adapter_config.json', dest / 'adapter_config.json')
    return dest


def probe_images(run, model, rows, adapter=None):
    """Same path as production (fuse in fp32, sample in fp16) without saving a pipeline."""
    from diffusers import StableDiffusionPipeline
    from semantic_teacher import native_generate, load_native
    from student import load_adapter
    c = read(run / 'config.json')
    if adapter is None:
        pipe = load_native(model)
    else:
        pipe = StableDiffusionPipeline.from_pretrained(str(model), torch_dtype=torch.float32,
                                                       safety_checker=None, local_files_only=True).to('cuda')
        load_adapter(pipe.unet, adapter, pipe)
        pipe.fuse_lora(safe_fusing=True); pipe.unload_lora_weights()
        pipe.to(torch_dtype=torch.float16)
        pipe.unet.eval(); pipe.set_progress_bar_config(disable=True)
    out = []
    for s in range(0, len(rows), c['generation_batch']):
        part = rows[s:s + c['generation_batch']]
        gens = [torch.Generator('cuda').manual_seed(c['seed'] * 1000000 + r['image_id']) for r in part]
        images = native_generate(pipe, [r['text'] for r in part], gens, c['inference_steps'])
        out += [torch.from_numpy(np.array(im.convert('RGB'), copy=True)) for im in images]
    del pipe; gc.collect(); torch.cuda.empty_cache()
    return torch.stack(out).permute(0, 3, 1, 2).float() / 127.5 - 1


def match(measure, target, max_probes):
    """Safeguarded interpolation for measure(alpha) = target, with measure(0) = 0."""
    history = [(1.0, measure(1.0))]
    lo, hi = (0.0, 0.0), None
    while True:
        a, value = history[-1]
        if abs(value - target) <= TOL or len(history) >= max_probes:
            break
        if value < target:
            lo = (a, value)
        else:
            hi = (a, value)
        if hi is None:
            next_a = a * 1.25
        else:
            frac = min(.9, max(.1, (target - lo[1]) / max(hi[1] - lo[1], 1e-9)))
            next_a = lo[0] + frac * (hi[0] - lo[0])
        history.append((next_a, measure(next_a)))
    best = min(history, key=lambda x: abs(x[1] - target))
    return best, history


def calibrate(run, out, n, max_probes):
    import lpips
    if (out / 'calibration.json').exists():
        return read(out / 'calibration.json')
    rows = read(run / 'prompts.json')['validation'][:n]
    base = read(run / 'assets.json')['teacher_clean']
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    clean = probe_images(run, base, rows)
    old_lp, old_ps = paired(net, probe_images(run, run / 'old_refine600/merged_pipeline', rows), clean)
    target = float(old_lp.mean())
    print(f'target LPIPS old refine600 {target:.4f} n={n}', flush=True)
    result = {'split': 'validation', 'n': n, 'target_lpips': target, 'old_psnr': float(old_ps.mean()),
              'tolerance': TOL, 'teachers': {}}
    for key, source in TEACHERS.items():
        def measure(alpha):
            folder = scaled_adapter(run / source, out / 'probe' / key, alpha)
            value = float(paired(net, probe_images(run, base, rows, folder), clean)[0].mean())
            print(f'probe {key} alpha {alpha:.4f} LPIPS {value:.4f}', flush=True)
            return value
        (alpha, value), history = match(measure, target, max_probes)
        result['teachers'][key] = {'alpha': alpha, 'lpips': value, 'matched': abs(value - target) <= TOL,
                                   'history': history}
    write(out / 'calibration.json', result)
    return result


def test(run, out, calibration):
    from semantic_teacher import generate_set, load_native
    from semantic_teacher_train import merge_teacher
    sets = {}
    for key, source in TEACHERS.items():
        folder = out / key
        if not (folder / 'merge_test.json').exists():
            scaled_adapter(run / source, folder, calibration['teachers'][key]['alpha'])
        model = merge_teacher(run, folder)
        pipe = load_native(model)
        sets[key] = f'teacher_{key}_test'
        generate_set(run, model, 'test', sets[key], pipe)
        del pipe; gc.collect(); torch.cuda.empty_cache()
    original = evaluate.SETS
    evaluate.SETS = sets
    evaluate.score(run)
    evaluate.SETS = original


def test_quality(run, out):
    import lpips
    from common import image_name
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    n = len(read(run / 'prompts.json')['test'])
    labels = {**evaluate.SETS, **{k: f'teacher_{k}_test' for k in TEACHERS}}
    result = {}
    clean = load_images([run / 'images' / labels['clean'] / image_name(i) for i in range(n)])
    for key in ('old', 'v2', 'v2k1', *TEACHERS):
        lp, ps = paired(net, load_images([run / 'images' / labels[key] / image_name(i) for i in range(n)]), clean)
        result[key] = {'lpips': float(lp.mean()), 'psnr': float(ps.mean())}
    write(out / 'quality.json', result)


def efficiency(wm, null):
    return (wm.mean(-1) - null.mean(-1)) / (wm.std(-1) + null.std(-1))


def crossfit_tpr(wm, null):
    """Threshold from one half of the null, TPR and FPR on the other half."""
    half = np.arange(len(wm)) % 2; tp, fp = [], []
    for k in (0, 1):
        thr = np.quantile(null[half != k], .99, method='higher')
        tp += (wm[half == k] > thr).tolist(); fp += (null[half == k] > thr).tolist()
    return float(np.mean(tp)), float(np.mean(fp))


def analyse(run, out):
    quality = read(out / 'quality.json')
    keys = {'old': 'old', 'v2': 'new', 'v2k1': 'new', **{k: 'new' for k in TEACHERS}}
    data = {k: np.load(run / f'eval/coords_{k}.npz') for k in ('clean', *keys)}
    n = len(data['clean']['new__none'])
    index = np.random.default_rng(20261122).integers(0, n, (BOOT, n))
    q = 100 * .025 / len(evaluate.ATTACKS)
    table, verdict = {}, {k: {'better': [], 'worse': [], 'unclear': []} for k in TEACHERS}
    for attack in evaluate.ATTACKS:
        table[attack] = row = {}; boot = {}
        for key, car in keys.items():
            s = data[key][f'signs_{car}']
            qm = data[key][f'{car}__{attack}'] * s; qc = data['clean'][f'{car}__{attack}'] * s
            wm, null = qm.mean(1), qc.mean(1)
            j = float(efficiency(wm, null)); tpr, fpr = crossfit_tpr(wm, null)
            row[key] = {'shift': float(wm.mean() - null.mean()), 'bit_min': float((qm - qc).mean(0).min()),
                        'J': j, 'n99': (Z / j) ** 2 if j > 0 else None, 'TPR': tpr, 'FPR': fpr}
            if key == 'old' or key in TEACHERS:
                boot[key] = efficiency(wm[index], null[index])
        for key in TEACHERS:
            lo, hi = np.percentile(boot[key] - boot['old'], [q, 100 - q])
            row[key]['J_minus_old_ci'] = [float(lo), float(hi)]
            verdict[key]['better' if lo > 0 else 'worse' if hi < 0 else 'unclear'].append(attack)
    for key in TEACHERS:
        gap = quality[key]['lpips'] - quality['old']['lpips']
        verdict[key].update(lpips_gap=gap, valid=abs(gap) <= TEST_TOL)
    write(out / 'summary.json', {'table': table, 'verdict': verdict, 'quality': quality, 'rule': __doc__})
    print('QUALITY', quality)
    for attack, row in table.items():
        print(f'{attack:11s} ' + ' | '.join(
            f"{k} d={row[k]['shift']:.2f} min={row[k]['bit_min']:.2f} J={row[k]['J']:.3f} TPR={row[k]['TPR']*100:.1f}"
            for k in keys))
    print('VERDICT', verdict, flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args(); run = a.run.resolve()
    set_title()
    from semantic_teacher import numerical_policy
    numerical_policy()
    if a.smoke:
        out = run / 'smoke_equal_lpips'
        cal = calibrate(run, out, n=8, max_probes=2)
        from semantic_teacher_train import merge_teacher
        key = next(iter(TEACHERS))
        merge_teacher(run, scaled_adapter(run / TEACHERS[key], out / key, cal['teachers'][key]['alpha']))
        print('EQUAL LPIPS SMOKE PASSED', flush=True); return
    if not (run / 'eval/summary.json').exists():
        raise RuntimeError('Evaluation must finish first')
    out = run / 'equal_lpips'; out.mkdir(exist_ok=True)
    cal = calibrate(run, out, N_VAL, MAX_PROBES)
    test(run, out, cal); test_quality(run, out); analyse(run, out)
    print('EQUAL LPIPS DONE', flush=True)


if __name__ == '__main__':
    main()
