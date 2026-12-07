"""Is a term redundant? Cosine of its gradient at the original k1 teacher (no update is made).

Values being correlated is not enough: only the gradient direction enters the update.
"""
import argparse
from pathlib import Path

import torch

from common import read_json, write_json
from lean_refine import Teacher, NATIVE_EVERY, dense, norm
from structure_margin_objectives import ms_ssim


def cosine(a, b):
    return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b))) / max(norm(a) * norm(b), 1e-30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batches', type=int, default=12)
    a = p.parse_args()
    m = Teacher(read_json(a.inputs))
    rng = torch.Generator('cpu').manual_seed(m.config['seed'])
    order = torch.randperm(len(m.rows), generator=rng).tolist()
    records = []
    for step in range(a.batches):
        ids = order[4 * step:4 * step + 4]
        noise = torch.randn((4, 4, 64, 64), generator=rng)
        t = torch.randint(0, 1000, (4,), generator=rng)
        clean, text, noisy = m.prepare(ids, noise, t)
        loss, parts = m.objective(text, noisy, t.cuda())
        record = {'step': step + 1, **{k: float(v.detach()) for k, v in parts.items()}}
        if (t <= 500).any():
            grad = lambda x, keep=True: dense(torch.autograd.grad(x, m.params, retain_graph=keep, allow_unused=True), m.params)
            preserve, sem, cycle = grad(parts['preserve']), grad(parts['sem']), grad(parts['sem_cycle'], False)
            with_cycle = [p_ + .8 * (s + .5 * c) for p_, s, c in zip(preserve, sem, cycle)]
            without = [p_ + 1.2 * s for p_, s in zip(preserve, sem)]
            record.update(cos_sem_cycle=cosine(sem, cycle), cos_objective_without_cycle=cosine(with_cycle, without))
            del preserve, sem, cycle, with_cycle, without
        del loss, parts
        if (step + 1) % NATIVE_EVERY == 0:
            totals = {k: [torch.zeros_like(x) for x in m.params] for k in ('lpips', 'pixel', 'structure')}
            for part in m.native(ids, clean, text):
                x, y = part['marked'], part['paired']
                terms = {'lpips': part['lpips'], 'pixel': (x - y).square().mean((1, 2, 3)),
                         'structure': 1 - ms_ssim((x + 1) / 2, (y + 1) / 2)}
                for i, (key, value) in enumerate(terms.items()):
                    grads = torch.autograd.grad(value.sum() / 4, m.params, retain_graph=i < 2, allow_unused=True)
                    for total, g in zip(totals[key], dense(grads, m.params)):
                        total.add_(g)
            L, P, S = totals['lpips'], totals['pixel'], totals['structure']
            full = [l + .1 * q + .25 * s for l, q, s in zip(L, P, S)]
            record.update(cos_quality_lpips_only=cosine(full, L),
                          cos_quality_without_pixel=cosine(full, [l + .25 * s for l, s in zip(L, S)]))
            del totals, L, P, S, full
        print(record, flush=True)
        records.append(record)
    summary = {}
    for key in ('cos_sem_cycle', 'cos_objective_without_cycle', 'cos_quality_lpips_only', 'cos_quality_without_pixel'):
        v = sorted(r[key] for r in records if key in r)
        summary[key] = {'n': len(v), 'min': v[0], 'median': v[len(v) // 2], 'max': v[-1]}
    write_json(a.out, {'records': records, 'summary': summary})
    print('AUDIT', summary, flush=True)


if __name__ == '__main__':
    main()
