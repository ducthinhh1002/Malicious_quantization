"""End-to-end generation latency, one variant and batch size per process (same GPU, FP16 pipeline, FP32 reader).

Timed with CUDA events: denoise (pipe -> final latent, incl. prompt encoding) | inject (reader text encoding, K reader
forward+backward and latent updates) | decode (VAE decoder) | postprocess (to PIL). Not timed: model/carrier loading,
calibration, saving, offline verification. 3 warm-up iterations, then 20 measured iterations on test prompts.
usage: bench.py <clean|inject1|inject3|inject5|twophase> <batch> <eta>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from common import read_json, write_json
import method as M

WARMUP, ITERS = 3, 20


def gpu_state():
    return subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.strip().splitlines()


def stats(v):
    v = np.asarray(v)
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)),
            'min': float(v.min()), 'max': float(v.max())}


def main(variant, batch, eta):
    from semantic_teacher_train import merge_teacher
    model_path = merge_teacher(M.TWOPHASE / 'eval', M.TWOPHASE / 'refine') if variant == 'twophase' else None
    k = int(variant[6:]) if variant.startswith('inject') else 0
    model = M.Injector(model=model_path, reader=k > 0)
    torch.cuda.synchronize()
    static = torch.cuda.memory_allocated() / 2**30
    rows = M.rows_of('test')
    times = {p: [] for p in ('denoise', 'inject', 'decode', 'postprocess', 'total')}
    before = gpu_state()
    for it in range(WARMUP + ITERS):
        if it == WARMUP:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        picked = [rows[(it * batch + j) % len(rows)] for j in range(batch)]
        prompts, seeds = [r['text'] for r in picked], model.seeds(picked)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        torch.cuda.synchronize()
        ev[0].record()
        z = model.denoise(prompts, seeds)
        ev[1].record()
        if k:
            z = model.inject(z, prompts, k, eta)[0][k]
        ev[2].record()
        image = model.decode_tensor(z)
        ev[3].record()
        images = model.postprocess(image)
        ev[4].record()
        torch.cuda.synchronize()
        assert len(images) == batch
        if it >= WARMUP:
            parts = [ev[i].elapsed_time(ev[i + 1]) / 1000 for i in range(4)]
            for name, value in zip(('denoise', 'inject', 'decode', 'postprocess'), parts):
                times[name].append(value)
            times['total'].append(ev[0].elapsed_time(ev[4]) / 1000)
    summary = {name: stats(v) for name, v in times.items()}
    summary['images_per_s'] = batch / summary['total']['mean']
    summary['peak_gib'] = torch.cuda.max_memory_allocated() / 2**30
    summary['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
    summary['static_gib'] = static
    out = {'variant': variant, 'batch': batch, 'eta': eta if k else None, 'updates': k, 'warmup': WARMUP, 'iterations': ITERS,
           'device': torch.cuda.get_device_name(0), 'dtype': 'float16 pipeline; float32 reader',
           'gpu_state_before': before, 'gpu_state_after': gpu_state(), 'times': times, 'summary': summary,
           'provenance': M.provenance(), 'model': str(model_path or model.assets['teacher_clean'])}
    path = M.RUN / 'bench' / f'{variant}_b{batch}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    print('BENCH', variant, batch, json.dumps({k: v for k, v in summary.items()}), flush=True)


if __name__ == '__main__':
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
