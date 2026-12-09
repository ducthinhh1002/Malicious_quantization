"""TrustMark teacher on SD3.5 Medium (server .21, GPU1).

Clean SD3.5 images: exactly the generate_set() of structure32_sd35/method.py (StableDiffusion3Pipeline, BF16, 40 steps,
CFG 4.5, 512 px, batch 16, generator per image seeded with config.seed * 1e6 + image_id, latent -> VAE decode
(latent / scaling + shift) -> image_processor.postprocess), on the structure32 prompts (train 5000, test 1000,
calibration 5000). Identical prompts/seeds/settings as the clean SD3.5 images on .23, checked by sha256.

Watermark: the author TrustMark code and Q checkpoint already used by the SD2.1 TrustMark teacher on .21
(/var/lib/baseline_mentor35/benchmark/methods/trustmark/official/python), unchanged call of benchmark/methods/native.py:
    TrustMark(use_ECC=False, model_type='Q', loadRemover=False);  key = default_rng(0).integers(0, 2, 100)
    tm.encode(clean_image, key_string, MODE='binary')   (default WM_STRENGTH 1.0, WM_MERGE bilinear), post-hoc.
Reader (native.py coordinates): get_the_image_for_processing -> BILINEAR 245 -> [-1, 1] -> decoder raw 100 logits;
score = number of bits matching the key. Threshold: 1% FPR on the 5000 clean calibration images, detection score > thr
(strict, as the SD2.1 TrustMark runs).

usage: gen_trustmark.py clean | embed | score
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

B = Path('/var/lib/sd35_trustmark')
MODEL = B / 'models/sd35m'
PROMPTS = Path('/var/lib/structure32_student12500/runs/structure32/prompts.json')
CONFIG = Path('/var/lib/structure32_student12500/runs/structure32/config.json')
TM_CODE = Path('/var/lib/baseline_mentor35/benchmark/methods/trustmark/official/python')
STEPS, CFG, RES, GEN_BATCH = 40, 4.5, 512, 16
SPLITS = {'train': 5000, 'test': 1000, 'calibration': 5000}


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.partial'); tmp.write_text(json.dumps(v, indent=2)); tmp.replace(p)


def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def name(i):
    return f'sample_{i:06d}.png'


def finish(out, rows, seeds):
    entries = [{'file_name': name(i), 'text': r['text'], 'seed': seeds[i], 'sha256': sha(out / name(i))} for i, r in enumerate(rows)]
    with (out / 'metadata.jsonl').open('w', encoding='utf8') as f:
        for r in entries:
            f.write(json.dumps({k: r[k] for k in ('file_name', 'text')}) + '\n')
    write(out / 'image_hashes.json', entries)


def clean():
    from diffusers import StableDiffusion3Pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    prompts, seed0 = read(PROMPTS), read(CONFIG)['seed']
    for split, n in SPLITS.items():
        out = B / 'images' / f'clean_{split}'
        rows = prompts[split][:n]; seeds = [seed0 * 1000000 + r['image_id'] for r in rows]
        if (out / 'image_hashes.json').exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        write(out / 'generation.json', {'model': read(B / 'models/sd35m.json'), 'split': split, 'prompts_sha256': sha(PROMPTS),
                                        'seeds': seeds, 'steps': STEPS, 'cfg': CFG, 'resolution': RES, 'batch_size': GEN_BATCH,
                                        'dtype': 'bfloat16', 'scheduler': type(pipe.scheduler).__name__, 'native': True})
        for start in range(0, n, GEN_BATCH):
            batch = rows[start:start + GEN_BATCH]; paths = [out / name(start + j) for j in range(len(batch))]
            if all(p.exists() for p in paths):
                continue
            gens = [torch.Generator('cuda').manual_seed(x) for x in seeds[start:start + len(batch)]]
            with torch.inference_mode():
                latent = pipe([r['text'] for r in batch], generator=gens, num_inference_steps=STEPS, guidance_scale=CFG,
                              height=RES, width=RES, output_type='latent').images
                if not torch.isfinite(latent).all():
                    raise ValueError('nonfinite generated latent')
                image = pipe.vae.decode(latent / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor).sample
                if not torch.isfinite(image).all():
                    raise ValueError('nonfinite decoded image')
                images = pipe.image_processor.postprocess(image, output_type='pil')
            for image, p in zip(images, paths):
                tmp = p.with_suffix('.partial.png'); image.save(tmp); tmp.replace(p)
            if start % 800 == 0:
                print(f'clean_{split}: {start + len(batch)}/{n}', flush=True)
        finish(out, rows, seeds)
        print(f'clean_{split}: done', flush=True)


def trustmark():
    sys.path.insert(0, str(TM_CODE))
    from trustmark import TrustMark
    tm = TrustMark(use_ECC=False, verbose=False, model_type='Q', loadRemover=False, device='cuda')
    key = np.random.default_rng(0).integers(0, 2, 100).tolist()
    return tm, key


def embed():
    from PIL import Image
    tm, key = trustmark(); secret = ''.join(map(str, key))
    write(B / 'trustmark_key.json', {'key': key, 'rule': 'np.random.default_rng(0).integers(0, 2, 100)', 'model_type': 'Q',
                                     'use_ECC': False, 'MODE': 'binary', 'WM_STRENGTH': 'default (1.0)', 'code': str(TM_CODE),
                                     'checkpoints': {p.name: sha(p) for p in sorted((TM_CODE / 'trustmark/models').glob('*'))}})
    prompts = read(PROMPTS)
    for split in ('train', 'test'):
        src, out = B / 'images' / f'clean_{split}', B / 'images' / f'teacher_wm_{split}'
        if (out / 'image_hashes.json').exists():
            continue
        out.mkdir(parents=True, exist_ok=True); n = SPLITS[split]
        for i in range(n):
            p = out / name(i)
            if p.exists():
                continue
            with Image.open(src / name(i)) as im:
                wm = tm.encode(im.convert('RGB'), secret, MODE='binary')
            tmp = p.with_suffix('.partial.png'); wm.save(tmp); tmp.replace(p)
            if i % 1000 == 0:
                print(f'teacher_wm_{split}: {i + 1}/{n}', flush=True)
        finish(out, prompts[split][:n], [r['seed'] for r in read(src / 'image_hashes.json')])
        write(out / 'generation.json', {'clean_source': str(src), 'clean_manifest_sha256': sha(src / 'image_hashes.json'),
                                        'watermark': read(B / 'trustmark_key.json')})
        print(f'teacher_wm_{split}: done', flush=True)


def matches(tm, key, folder, n):
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    out = []
    for start in range(0, n, 8):
        batch = []
        for i in range(start, min(start + 8, n)):
            with Image.open(folder / name(i)) as im:
                batch.append(to_tensor(tm.get_the_image_for_processing(im.convert('RGB')).resize((245, 245), Image.Resampling.BILINEAR)) * 2 - 1)
        with torch.inference_mode():
            logits = tm.decoder.decoder(torch.stack(batch).cuda()).float().cpu().numpy()
        out.append((logits > 0) == np.asarray(key, dtype=bool))
    return np.concatenate(out)


def score():
    tm, key = trustmark(); res = {}
    m = {k: matches(tm, key, B / 'images' / k, SPLITS[k.split('_')[-1]]) for k in ('clean_calibration', 'clean_test', 'teacher_wm_test')}
    cal = m['clean_calibration'].sum(1)
    thr = float(np.quantile(cal, .99, method='higher'))       # detection: score > thr  ->  empirical FPR <= 1%
    for k, v in m.items():
        s = v.sum(1)
        res[k] = {'bit_acc': float(v.mean()), 'exact100': float((s == 100).mean()), 'mean_matches': float(s.mean()),
                  'detect_rate': float((s > thr).mean()), 'n': int(len(s))}
    write(B / 'threshold.json', {'threshold_matches': thr, 'rule': 'detected if matching bits > threshold',
                                 'calibration': 'clean SD3.5 calibration 5000', 'empirical_fpr': float((cal > thr).mean())})
    write(B / 'teacher_results.json', res)
    print('THRESHOLD', thr, 'FPR', float((cal > thr).mean()), flush=True)
    print('TEACHER', json.dumps(res), flush=True)


def parity():
    """sha256 of every clean image vs the .23 manifests of the same split (copied via the local machine)."""
    res = {}
    for split in SPLITS:
        ours = {r['file_name']: r['sha256'] for r in read(B / 'images' / f'clean_{split}' / 'image_hashes.json')}
        ref = read(B / 'parity23' / f'clean_{split}.json')
        ref = {(r.get('file_name') or r.get('file')): r['sha256'] for r in ref}
        same = sum(ours.get(k) == v for k, v in ref.items())
        res[split] = {'n_ref': len(ref), 'identical': same}
    write(B / 'parity23.json', res)
    print('PARITY', json.dumps(res), flush=True)


if __name__ == '__main__':
    {'clean': clean, 'parity': parity, 'embed': embed, 'score': score}[sys.argv[1]]()
