"""Two measurements that decide the single-phase design. Nothing is trained.

weights : at the original k1 teacher, gradients of the three terms of
          O = P + 0.8 (S + 0.5 C)  (per batch, and their mean over batches) and how
          coefficient-free alternatives compare with O.
tradeoff: k1 at reduced LoRA strength vs refine600 on validation prompts. Does a proxy-only
          teacher reach refine600's quality with the same detection?
"""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch

from common import read_json, write_json

REFINE600 = Path('/var/lib/structure32_teacher_refine600')


def inner(a, b):
    return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b)))


def weights(inputs, batches):
    from lean_refine import Teacher, dense, norm
    m = Teacher(inputs)
    rng = torch.Generator('cpu').manual_seed(12345)
    order = torch.randperm(len(m.rows), generator=rng).tolist()
    names = ('preserve', 'sem', 'sem_cycle')
    mean = {k: [torch.zeros_like(p) for p in m.params] for k in names}
    records = []

    def compare(g):
        P, S, C = (g[k] for k in names)
        combine = lambda a, b, c: [a * p + b * s + c * y for p, s, y in zip(P, S, C)]
        ref = combine(1, .8, .4)
        nref = norm(ref)
        options = {'P+C': (1, 0, 1), 'P+S': (1, 1, 0), 'P+S+C': (1, 1, 1), 'P+mean(S,C)': (1, .5, .5),
                   '0.4 instead of 0.8': (1, .4, .2), '1.6 instead of 0.8': (1, 1.6, .8), 'watermark only': (0, .8, .4)}
        out = {}
        for key, (a, b, c) in options.items():
            v = combine(a, b, c); n = norm(v)
            out[key] = {'cos_to_O': inner(v, ref) / max(n * nref, 1e-30), 'norm_ratio': n / max(nref, 1e-30)}
        nw = norm([.8 * s + .4 * y for s, y in zip(S, C)])
        return {'norm_P': norm(P), 'norm_S': norm(S), 'norm_C': norm(C),
                'P_over_weighted_watermark': norm(P) / max(nw, 1e-30), 'options': out}

    used = 0
    for step in range(batches):
        ids = order[4 * step:4 * step + 4]
        noise = torch.randn((4, 4, 64, 64), generator=rng)
        t = torch.randint(0, 1000, (4,), generator=rng)
        _, text, noisy = m.prepare(ids, noise, t)
        if not (t <= 500).any():
            continue
        _, parts = m.objective(text, noisy, t.cuda())
        g = {k: dense(torch.autograd.grad(parts[k], m.params, retain_graph=k != 'sem_cycle', allow_unused=True), m.params)
             for k in names}
        for k in names:
            for total, value in zip(mean[k], g[k]):
                total.add_(value)
        used += 1
        records.append({'step': step + 1, **compare(g)})
        del g, parts
    for k in names:
        for total in mean[k]:
            total.div_(used)
    median = {key: float(np.median([r['options'][key]['cos_to_O'] for r in records])) for key in records[0]['options']}
    result = {'batches': used, 'per_batch_median_cos_to_O': median,
              'per_batch_median_P_over_watermark': float(np.median([r['P_over_weighted_watermark'] for r in records])),
              'expected_gradient': compare(mean), 'records': records}
    del m, mean
    gc.collect(); torch.cuda.empty_cache()
    return result


def tradeoff(inputs, n, alphas):
    import lpips
    from diffusers import StableDiffusionPipeline
    from safetensors.torch import load_file
    from semantic_teacher import extractor, native_generate, load_native
    from semantic_carrier import SemanticCarrier
    from student import load_adapter
    from attacks import attack
    from evaluate import efficiency
    source = Path(inputs['source_run'])
    c = read_json(source / 'config.json')
    base = read_json(source / 'assets.json')['teacher_clean']
    rows = read_json(source / 'prompts.json')['validation'][:n]

    def generate(adapter=None, alpha=1.0):
        if adapter is None:
            pipe = load_native(base)
        else:
            pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=torch.float32, safety_checker=None,
                                                           local_files_only=True).to('cuda')
            load_adapter(pipe.unet, Path(adapter), pipe)
            with torch.no_grad():
                for name, p in pipe.unet.named_parameters():
                    if 'lora_B' in name:
                        p.mul_(alpha)
            pipe.fuse_lora(safe_fusing=True); pipe.unload_lora_weights()
            pipe.to(dtype=torch.float16)                    # `torch_dtype=` is silently ignored here
            if pipe.unet.dtype != torch.float16:
                raise RuntimeError('not the production float16 path')
            pipe.unet.eval(); pipe.set_progress_bar_config(disable=True)
        images = []
        for s in range(0, n, c['generation_batch']):
            part = rows[s:s + c['generation_batch']]
            gens = [torch.Generator('cuda').manual_seed(c['seed'] * 1000000 + r['image_id']) for r in part]
            for im in native_generate(pipe, [r['text'] for r in part], gens, c['inference_steps']):
                images.append(torch.from_numpy(np.array(im.convert('RGB'), copy=True)).permute(2, 0, 1).float() / 255)
        del pipe; gc.collect(); torch.cuda.empty_cache()
        return images

    sets = {'clean': generate(), 'refine600': generate(REFINE600)}
    for alpha in alphas:
        sets[f'k1x{alpha}'] = generate(inputs['k1'], alpha)
    ext = extractor(source)
    carrier = SemanticCarrier.load(source / 'carrier', 'cuda')
    s_ = carrier.signs.cpu().numpy()
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    result, null = {}, {}
    for key, images in sets.items():
        row = {}
        if key != 'clean':
            values = []
            for s in range(0, n, 16):
                with torch.no_grad():
                    values += net(torch.stack(images[s:s + 16]).cuda() * 2 - 1,
                                  torch.stack(sets['clean'][s:s + 16]).cuda() * 2 - 1).flatten().tolist()
            row['lpips'] = float(np.mean(values))
        for name in ('none', 'crop0.9', 'rot5', 'drop0.9'):
            q = []
            for s in range(0, n, 8):
                idx = range(s, min(s + 8, n))
                x = torch.stack([attack(images[i], name, i) for i in idx]).cuda() * 2 - 1
                with torch.no_grad():
                    f = ext.encode_latent(ext.image_latent(x), text_hidden=ext.text([rows[i]['text'] for i in idx]))
                    q.append(carrier.coordinates(f).cpu())
            q = torch.cat(q).numpy() * s_
            if key == 'clean':
                null[name] = q
            else:
                w, z = q.mean(1), null[name].mean(1)
                row[name] = {'shift': float(w.mean() - z.mean()), 'J': float(efficiency(w, z)),
                             'bit_min': float((q - null[name]).mean(0).min())}
        if key != 'clean':
            result[key] = row
            print('TRADEOFF', key, row, flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batches', type=int, default=48)
    p.add_argument('--n', type=int, default=200)
    a = p.parse_args()
    from semantic_teacher import numerical_policy
    numerical_policy()
    inputs = read_json(a.inputs)
    trade = tradeoff(inputs, a.n, (1.0, 0.8, 0.65))
    write_json(a.out, {'tradeoff': trade})
    w = weights(inputs, a.batches)
    write_json(a.out, {'tradeoff': trade, 'weights': w})
    print('WEIGHTS', {k: v for k, v in w.items() if k != 'records'}, flush=True)
    print('DIAGNOSE DONE', flush=True)
