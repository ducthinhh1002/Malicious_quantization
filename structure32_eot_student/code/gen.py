"""Training images of the attack-aware per-bit-hinge latent embedding (pilot eot.py, unchanged: margin 1.0, Adam lr 0.01,
5 channels) on the structure32 TRAIN prompts and seeds that the twophase teacher images used (seed = 1e6*seed + image_id).
One run of 40 Adam steps saves both the 20-step and the 40-step images. usage: gen.py <worker> <n_workers> | finalize"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
import method as M
import eot as E
from common import read_json, write_json, freeze, sha256, image_name

B = Path('/var/lib/structure32_eot_student')
SRC = {k: B / f'sources/structure32_eot_s{k}' for k in (20, 40)}
TWO = Path('/var/lib/structure32_twophase_students/sources/structure32')
CH, SUB = 16, 4
assert E.SNAP == (10, 20, 40) and E.MARGIN == 1.0 and E.LR == 0.01


def out(k):
    return SRC[k] / 'images/teacher_wm_train'


def worker(w, n):
    rows = read_json(M.SOURCE / 'prompts.json')['train']
    assert sha256(M.SOURCE / 'prompts.json') == sha256(TWO / 'prompts.json')
    model = M.Injector(); seeds = model.seeds(rows)
    assert seeds == read_json(TWO / 'images/teacher_wm_train/generation.json')['seeds']
    for k in SRC:
        out(k).mkdir(parents=True, exist_ok=True)
    rec = B / 'gen/chunks'; rec.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), CH):
        if (start // CH) % n != w or (rec / f'{start:06d}.npz').exists():
            continue
        t0 = time.monotonic(); pr = [r['text'] for r in rows[start:start + CH]]
        z0 = model.denoise(pr, seeds[start:start + len(pr)]); hidden = model.ext.text(pr)
        torch.manual_seed(start)
        parts = [E.embed(model, z0[i:i + SUB], hidden[i:i + SUB]) for i in range(0, len(z0), SUB)]
        torch.cuda.empty_cache()
        r = {}
        for k in SRC:
            z = torch.cat([p[0][k] for p in parts])
            r[f'relnorm_s{k}'] = ((z - z0.float()).flatten(1).norm(dim=1) / z0.float().flatten(1).norm(dim=1)).cpu().numpy()
            with torch.no_grad():
                r[f'latent_s{k}'] = (model.coordinates(z, hidden) * model.signs).cpu().numpy()
            M.save_pngs(model.decode(z), out(k), start)
        r['loss'] = torch.stack([p[1] for p in parts]).mean(0).cpu().numpy()
        tmp = rec / f'{start:06d}.partial.npz'; np.savez_compressed(tmp, **r); tmp.replace(rec / f'{start:06d}.npz')
        print(f'worker {w} chunk {start} {time.monotonic() - t0:.0f}s', flush=True)


def finalize():
    rows = read_json(M.SOURCE / 'prompts.json')['train']
    seeds = read_json(TWO / 'images/teacher_wm_train/generation.json')['seeds']
    assert len(list((B / 'gen/chunks').glob('[0-9]*.npz'))) == (len(rows) + CH - 1) // CH
    for k in SRC:
        o = out(k)
        freeze(o / 'generation.json', {**read_json(TWO / 'images/teacher_wm_train/generation.json'),
                                       'embedding': f'attack-aware per-bit hinge on the final latent, {k} Adam steps',
                                       'embedding_code': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}})
        entries = [{'file_name': image_name(i), 'text': r['text'], 'seed': seeds[i], 'sha256': sha256(o / image_name(i))}
                   for i, r in enumerate(rows)]
        with (o / 'metadata.jsonl').open('w', encoding='utf8') as f:
            for e in entries:
                f.write(json.dumps({x: e[x] for x in ('file_name', 'text')}) + '\n')
        freeze(o / 'image_hashes.json', entries)
    print('FINALIZED', flush=True)


if __name__ == '__main__':
    import setproctitle
    setproctitle.setproctitle('VLLM::Enginecore')
    if sys.argv[1] == 'finalize':
        finalize()
    else:
        worker(int(sys.argv[1]), int(sys.argv[2]))
