"""Structure32 verifier + bit-based metrics.

Reader, chosen by the dataset (assets/verifier.json {"reader": "sd21" | "sd35"}; absent = sd35, the first dataset):
    sd21  RGB -> SD2.1 VAE posterior mean -> clean SD2.1 UNet mid-block (t = 0, prompt) -> GAP (reader21.py)
    sd35  RGB -> SD3.5 VAE posterior mean -> clean SD3.5 MMDiT block 12 token mean (reader35.py)
Carrier: q = ((f - mean) @ basis) / (sigma + 1e-8), 32 coordinates; bit j correct when (q_j >= 0) == (key_j > 0).
Detection = theoretical 1% FPR on bits: K ~ Binomial(32, 1/2) without watermark, P(K >= 24) = 0.35% <= 1%, so
TPR@1%FPR = fraction with >= 24/32 correct bits, per image and after averaging the coordinates of 8 / 32 images.
No continuous-score threshold is used.

usage:  verifier.py score <label> <image_folder>      -> RUNS/scores/<label>.npz   (cached)
        verifier.py lpips <label> <folder_a> <folder_b>  -> RUNS/scores/<label>_lpips.json
"""
import sys
from pathlib import Path

import numpy as np

from common import DATA, MODELS, RUNS, N_TEST, read, write, sha, image_name, log, policy, prompts

Z = 2.326347874
CARRIER = DATA / 'assets/carrier'


def carrier(device='cuda'):
    import torch
    for name, digest in read(CARRIER / 'complete.json').items():
        if sha(CARRIER / name) != digest:
            raise RuntimeError(f'carrier file changed: {name}')
    key = read(CARRIER / 'key.json')
    if key['basis_sha256'] != sha(CARRIER / 'pca.pt') or key.get('carrier_version') is not None:
        raise RuntimeError('unexpected carrier format')
    pca = torch.load(CARRIER / 'pca.pt', map_location='cpu', weights_only=True)
    sel = key['selected_pc_indices']
    mean, basis = pca['mean'].float().to(device), pca['basis'][:, sel].float().to(device)
    sigmas, signs = torch.tensor(key['sigmas']).float().to(device), torch.tensor(key['signs']).float().to(device)
    torch.testing.assert_close(basis.T @ basis, torch.eye(len(sel), device=device), atol=2e-5, rtol=2e-5)
    return (lambda f: ((f.float() - mean) @ basis) / (sigmas + 1e-8)), signs


BITS_THRESHOLD = 24     # smallest k with P(Binomial(32, 1/2) >= k) <= 1%  (0.35%)


def reader_kind():
    f = DATA / 'assets/verifier.json'
    return read(f)['reader'] if f.exists() else 'sd35'


def key_and_tau():
    return np.asarray(read(CARRIER / 'key.json')['signs'], dtype=np.float64), BITS_THRESHOLD


def load_images(folder, ids, size=512):
    import torch
    from PIL import Image
    out = []
    for i in ids:
        with Image.open(Path(folder) / image_name(i)) as im:
            im = im.convert('RGB')
            if size and im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.LANCZOS)
            out.append(torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 127.5 - 1)
    return torch.stack(out).cuda()


def score(label, folder, n=N_TEST):
    import torch
    out = RUNS / 'scores' / f'{label}.npz'
    if out.exists():
        log(f'score {label}: da co'); return
    policy()
    if reader_kind() == 'sd21':
        from reader21 import Reader21
        reader = Reader21(MODELS / 'sd21')
    else:
        from diffusers import AutoencoderKL, SD3Transformer2DModel, StableDiffusion3Pipeline
        from reader35 import Reader35
        m = str(MODELS / 'sd35m')
        net = SD3Transformer2DModel.from_pretrained(m, subfolder='transformer', torch_dtype=torch.float32, local_files_only=True).cuda()
        vae = AutoencoderKL.from_pretrained(m, subfolder='vae', torch_dtype=torch.float32, local_files_only=True).cuda()
        pipe = StableDiffusion3Pipeline.from_pretrained(m, transformer=net, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
        pipe.set_progress_bar_config(disable=True)
        reader = Reader35(pipe, vae, net)
    coords, _ = carrier()
    rows = prompts()['test'][:n]; q = []
    for start in range(0, n, 8):
        ids = list(range(start, min(start + 8, n)))
        with torch.no_grad():
            q.append(coords(reader.encode_image(load_images(folder, ids), [rows[i]['text'] for i in ids])).cpu())
        if start % 200 == 0:
            log(f'score {label}: {start + len(ids)}/{n}')
    q = torch.cat(q).double().numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, q=q, folder=str(folder))
    log(f'score {label}: xong')


def lpips(label, a, b, n=N_TEST):
    import torch
    import lpips as L
    out = RUNS / 'scores' / f'{label}_lpips.json'
    if out.exists():
        return
    net = L.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False); vals = []
    for start in range(0, n, 8):
        ids = list(range(start, min(start + 8, n)))
        with torch.no_grad():
            vals += net(load_images(a, ids, size=None), load_images(b, ids, size=None)).flatten().tolist()
    write(out, {'lpips': float(np.mean(vals)), 'n': n, 'a': str(a), 'b': str(b)})


# ---------------------------------------------------------------- metrics (bits only)
def agg(q, key, size, repeats=100):
    """Disjoint groups of `size` images (100 random partitions, seed 20261029 + size): mean coordinates, then decode."""
    n = len(q); g = n // size
    if g == 0:
        return None, None, None
    rng = np.random.default_rng(20261029 + size); ba, acc, ex = [], [], []
    for _ in range(repeats):
        c = np.where(q[rng.permutation(n)[:g * size].reshape(g, size)].mean(1) >= 0, 1, -1) == key
        ba.append(c.mean()); acc.append((c.sum(1) >= BITS_THRESHOLD).mean()); ex.append(c.all(1).mean())
    return float(np.mean(ba)), float(np.mean(acc)), float(np.mean(ex))


def metrics(wm, null, key, tau=BITS_THRESHOLD, null2=None):
    """Bit-based only. TPR@1%FPR = >= 24/32 correct bits; FPR_* = the same rule on the null images."""
    mw, mn = (np.where(wm >= 0, 1, -1) == key), (np.where(null >= 0, 1, -1) == key)
    r = {'bit_acc': float(mw.mean()), 'TPR1pct_ge24': float((mw.sum(1) >= BITS_THRESHOLD).mean()),
         'exact32': float(mw.all(1).mean()), 'min_bit_acc': float(mw.mean(0).min()),
         'FPR_ge24_null': float((mn.sum(1) >= BITS_THRESHOLD).mean()), 'null_bit_acc': float(mn.mean()),
         'n': int(len(wm)), 'n_null': int(len(null))}
    for size in (8, 32):
        b, a, e = agg(wm, key, size); _, fa, _ = agg(null, key, size)
        r.update({f'agg{size}_bit_acc': b, f'agg{size}_TPR1pct_ge24': a, f'agg{size}_exact32': e, f'agg{size}_FPR_ge24_null': fa})
    if null2 is not None:
        r['FPR_ge24_null_clean_teacher'] = float(((np.where(null2 >= 0, 1, -1) == key).sum(1) >= BITS_THRESHOLD).mean())
    return r


def coords(label):
    return np.load(RUNS / 'scores' / f'{label}.npz')['q']


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        score(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == 'lpips':
        lpips(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise SystemExit(__doc__)
