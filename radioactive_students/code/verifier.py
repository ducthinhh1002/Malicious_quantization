"""Structure32 verifier on SD3.5 Medium (reader35, unchanged) + v35 carrier, and the metric set of score35.py.

    image (PNG, LANCZOS to 512 if needed) -> SD3.5 VAE posterior mean -> clean SD3.5 MMDiT, t = 0, prompt-conditioned
    -> token mean of the image stream after block 12 of 24 -> q = ((f - mean) @ basis) / (sigma + 1e-8)   (32 coords)
    bit j correct when sign(q_j) == key_j (q >= 0 -> +1);  score = mean_j key_j q_j;  detected when score >= tau.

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


def key_and_tau():
    return np.asarray(read(CARRIER / 'key.json')['signs'], dtype=np.float64), read(DATA / 'assets/calibration_target.json')['threshold']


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
    from diffusers import AutoencoderKL, SD3Transformer2DModel, StableDiffusion3Pipeline
    from reader35 import Reader35
    m = str(MODELS / 'sd35m')
    net = SD3Transformer2DModel.from_pretrained(m, subfolder='transformer', torch_dtype=torch.float32, local_files_only=True).cuda()
    vae = AutoencoderKL.from_pretrained(m, subfolder='vae', torch_dtype=torch.float32, local_files_only=True).cuda()
    pipe = StableDiffusion3Pipeline.from_pretrained(m, transformer=net, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    reader = Reader35(pipe, vae, net); coords, _ = carrier()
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


# ---------------------------------------------------------------- metrics (score35.py, + exact32 / min bit / 2nd null)
def agg32(q, key, seed=20261029 + 32, repeats=100):
    n = len(q); g = n // 32
    if g == 0:
        return None, None
    rng = np.random.default_rng(seed); ba, acc = [], []
    for _ in range(repeats):
        ids = rng.permutation(n)[:g * 32].reshape(g, 32)
        correct = np.where(q[ids].mean(1) >= 0, 1, -1) == key
        ba.append(correct.mean()); acc.append((correct.sum(1) >= 24).mean())
    return float(np.mean(ba)), float(np.mean(acc))


def metrics(wm, null, key, tau, null2=None):
    mw, mn = (np.where(wm >= 0, 1, -1) == key), (np.where(null >= 0, 1, -1) == key)
    sw, sn = (wm * key).mean(1), (null * key).mean(1)
    half, hit = np.arange(len(sw)) % 2, []
    for k in (0, 1):
        thr = np.quantile(sn[np.arange(len(sn)) % 2 != k], .99, method='higher')
        hit += list(sw[half == k] > thr)
    d = sw.mean() - sn.mean(); j = d / (sw.std() + sn.std())
    ba32, acc32 = agg32(wm, key); _, fpr32 = agg32(null, key)
    r = {'bit_acc': float(mw.mean()), 'accept24': float((mw.sum(1) >= 24).mean()), 'exact32': float((mw.sum(1) == 32).mean()),
         'min_bit_acc': float(mw.mean(0).min()), 'FPR24_null': float((mn.sum(1) >= 24).mean()),
         'score': float(sw.mean()), 'null_score': float(sn.mean()),
         'TPR_tau': float((sw >= tau).mean()), 'FPR_tau_null': float((sn >= tau).mean()),
         'TPR_null1': float(np.mean(hit)), 'n99': float((Z / j) ** 2) if j > 0 else None,
         'agg32_bit_acc': ba32, 'agg32_accept24': acc32, 'agg32_FPR24_null': fpr32, 'n': int(len(wm)), 'n_null': int(len(null))}
    if null2 is not None:
        m2, s2 = (np.where(null2 >= 0, 1, -1) == key), (null2 * key).mean(1)
        r.update(FPR24_null_sd35=float((m2.sum(1) >= 24).mean()), FPR_tau_null_sd35=float((s2 >= tau).mean()))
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
