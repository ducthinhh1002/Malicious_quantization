"""Teacher images on the OLD frozen Structure32 carrier (ea4aefe8, key, tau 0.4628 unchanged): amortized GN +
per-image secant (BFGS), 5 steps, per-bit margin 1, on the final latent of clean SD2.1 (native 50-step PNDM, CFG 7.5, FP16, 512 px,
seed = config.seed * 1e6 + image_id), decoded with the native VAE decoder + image_processor (as Inject-K).

Carrier: the old structure32 carrier of the source run (model.carrier, model.signs) - nothing redesigned.
Preconditioner G_bar: mean exact Gram of validation prompts 160..199 on the old carrier (gram_mean_sigma0.npy, pilots 3/4/7).
Splits: structure32 train (5000, watermarked only), test (1000 watermarked + 1000 clean).
usage: gen_cm.py   (resumable per chunk; writes only under /var/lib/structure32_inference_broyden/teacher_old_s5_m1)
"""
import json, time
from pathlib import Path
import numpy as np, torch
import method as M
import cm as C
from common import write_json, sha256, image_name

B = Path('/var/lib/structure32_inference_broyden'); OUT = B / 'teacher_old_s5_m1'
STEPS, MARGIN, CH = 5, 1.0, 16


def finish(folder, rows, seeds):
    entries = [{'file_name': image_name(i), 'text': r['text'], 'seed': seeds[i], 'sha256': sha256(folder / image_name(i))}
               for i, r in enumerate(rows)]
    with (folder / 'metadata.jsonl').open('w', encoding='utf8') as f:
        for e in entries:
            f.write(json.dumps({'file_name': e['file_name'], 'text': e['text']}) + '\n')
    write_json(folder / 'image_hashes.json', entries)


def main():
    t0 = time.monotonic(); OUT.mkdir(parents=True, exist_ok=True)
    model = M.Injector(); M.use_reader(model); ext = model.ext
    key = model.signs
    coords = lambda z, h: model.coordinates(z, h)
    gb = B / 'gram_mean_sigma0.npy'
    Gb = torch.from_numpy(np.load(gb)).cuda().float()
    write_json(OUT / 'generation.json', {
        'method': 'old structure32 carrier; amortized GN + per-image BFGS secant, per-bit margin target',
        'steps': STEPS, 'margin': MARGIN, 'lambda': C.LAM, 'carrier': str(M.SOURCE / 'carrier'),
        'carrier_complete_sha256': sha256(M.SOURCE / 'carrier/complete.json'), 'key': key.cpu().int().tolist(),
        'tau': model.tau, 'gbar': 'mean exact Gram, validation prompts 160..199 (old carrier)', 'gbar_sha256': sha256(gb),
        'generator': 'clean SD2.1 native 50-step PNDM, CFG 7.5, FP16, 512px; seed = config.seed*1e6 + image_id',
        'decoder': 'native VAE decode + image_processor.postprocess (Injector.decode)'})
    for split, n in (('test', 1000), ('train', 5000)):
        rows = M.rows_of(split)[:n]; seeds = model.seeds(rows)
        wm_dir = OUT / f'teacher_wm_{split}'
        if (wm_dir / 'image_hashes.json').exists():
            continue
        q_all, rel_all, sec = [], [], []
        for start in range(0, n, CH):
            ids = list(range(start, min(start + CH, n)))
            if all((wm_dir / image_name(i)).exists() for i in ids):
                continue
            pr = [rows[i]['text'] for i in ids]
            a = time.monotonic(); z0 = model.denoise(pr, seeds[start:start + len(ids)]).float(); hidden = model.ext.text(pr)
            z = C.amortized(coords, key, z0, hidden, Gb, MARGIN, STEPS, True)[STEPS]
            torch.cuda.synchronize(); sec.append(time.monotonic() - a)
            with torch.no_grad():
                q_all.append((coords(z, hidden) * key).cpu().numpy())
                rel_all.append(((z - z0).flatten(1).norm(dim=1) / z0.flatten(1).norm(dim=1)).cpu().numpy())
            M.save_pngs(model.decode(z), wm_dir, start)
            if start % 400 == 0:
                print(f'{split}: {start + len(ids)}/{n}  {sec[-1] / len(ids):.3f}s/img  {time.monotonic() - t0:.0f}s', flush=True)
        finish(wm_dir, rows, seeds)
        if q_all:
            Q = np.concatenate(q_all)
            write_json(wm_dir / 'latent_summary.json', {
                'latent_bit_acc': float((Q > 0).mean()), 'latent_bit32': float(((Q > 0).sum(1) == 32).mean()),
                'relnorm_mean': float(np.concatenate(rel_all).mean()), 'seconds_per_image_denoise_plus_embed': float(np.sum(sec) / n)})
        print(f'{split}: done', flush=True)
    print('GEN_CM DONE', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
