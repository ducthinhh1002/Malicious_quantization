"""Pilot 5 (.21): channel-matched carrier. Go / no-go measurement, nothing is trained.

Channel: latent z -> VAE decode -> RGB8 -> attack A -> VAE encode (posterior mean) -> frozen SD2.1 reader -> feature f (1280).
Design set (train prompts 0..511):
    S_nat  covariance of clean features f_none(z0)                       (natural variability)
    S_att  second moment of f_A(z0) - f_none(z0), A in {jpeg50, blur2, resize50, noise0.05}   (bias^2 + noise)
    Gamma  E[(J_A u)(J_A u)^T] * d from finite differences along random latent directions u (3.5% of ||z0||), A in
           {none, jpeg50 (residual frozen), blur2, resize50, noise (fixed)}: the gain of the effective channel
    carrier_new: top-32 generalized eigenvectors of (Gamma, S_nat + S_att + ridge) inside the top-256 PCA subspace of
           S_nat; q' = (f - mu) W, W^T (S_nat + S_att) W = I; key = random signs (seed 0).
Held-out (validation prompts 0..95), old Structure32 carrier vs carrier_new, same embedding code:
    exact per-image Gram (32 backward) on 48 images: diagonal dominance, sign-safe fraction, deviation from the mean
    clean-coordinate shift under real attacks (bias / clean std)
    embedding on the latent path: plain normalized gradient (eta 4), GN-1 (margin 1, mean-Gram preconditioner),
    amortized + secant 3 steps; evaluated through the real channel: none + 4 attacks; LPIPS to clean.
Writes only under /var/lib/structure32_inference_broyden/cm.
"""
import io, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
import method as M
from common import write_json

OUT = Path('/var/lib/structure32_inference_broyden/cm'); CH = 16
N_DESIGN, N_PROBE_IMG, PROBES, K_SUB, RIDGE, LAM = 512, 256, 8, 256, 0.05, 0.05
N_EVAL, N_GRAM = 96, 48
ATTACKS = ('jpeg50', 'blur2', 'resize50', 'noise0.05')
I32 = torch.eye(32, device='cuda')


def blur_op(sigma):
    r = int(3 * sigma + 0.5); t = torch.arange(-r, r + 1, device='cuda', dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k /= k.sum()
    def op(x):
        c = x.shape[1]
        x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, r), groups=c)
        return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(r, 0), groups=c)
    return op


BLUR = None


def jpeg_tensor(x, quality=50):
    out = []
    for im in ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy():
        b = io.BytesIO(); Image.fromarray(im).save(b, 'JPEG', quality=quality); b.seek(0)
        out.append(torch.from_numpy(np.array(Image.open(b).convert('RGB'), copy=True)).permute(2, 0, 1))
    return torch.stack(out).to(x.device).float() / 127.5 - 1


def rgb8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round() / 127.5 - 1


def attack(x, name, extra=None):
    """x: RGB8 in [-1, 1]. extra = frozen residual (jpeg) or fixed noise; None -> the real attack."""
    if name == 'none':
        return x
    if name == 'jpeg50':
        return jpeg_tensor(x) if extra is None else rgb8(x + extra)
    if name == 'blur2':
        return rgb8(BLUR(x))
    if name == 'resize50':
        return rgb8(F.interpolate(F.interpolate(x, size=256, mode='bicubic', antialias=True), size=512, mode='bicubic'))
    return rgb8(x + (0.1 * torch.randn_like(x) if extra is None else extra))


class Chan:
    def __init__(self, model):
        self.ext = model.ext; self.sf = model.ext.vae.config.scaling_factor

    @torch.no_grad()
    def decode(self, z):
        return rgb8(torch.cat([self.ext.vae.decode(z[i:i + 8].float() / self.sf).sample for i in range(0, len(z), 8)]))

    @torch.no_grad()
    def feat(self, x, hidden):
        return torch.cat([self.ext._latent_features(self.ext.image_latent(x[i:i + 8]), hidden[i:i + 8]) for i in range(0, len(x), 8)]).double()


def design(model, chan, rep):
    rows = M.rows_of('train')[:N_DESIGN]; seeds = model.seeds(rows)
    f_none, deltas, Y = [], [], []
    for start in range(0, N_DESIGN, CH):
        pr = [r['text'] for r in rows[start:start + CH]]
        z0 = model.denoise(pr, seeds[start:start + CH]).float(); hidden = model.ext.text(pr)
        x0 = chan.decode(z0); f0 = chan.feat(x0, hidden); f_none.append(f0.cpu())
        extra = {'jpeg50': jpeg_tensor(x0) - x0, 'noise0.05': 0.1 * torch.randn_like(x0)}
        base = {'none': f0}
        for a in ATTACKS:
            base[a] = chan.feat(attack(x0, a, extra.get(a)) if a == 'noise0.05' else attack(x0, a), hidden)
            deltas.append((base[a] - f0).cpu())
        if start < N_PROBE_IMG:
            zn = z0.flatten(1).norm(dim=1)
            for _ in range(PROBES):
                v = torch.randn_like(z0); d = v / v.flatten(1).norm(dim=1).view(-1, 1, 1, 1) * (0.035 * zn).view(-1, 1, 1, 1)
                xv = chan.decode(z0 + d)
                for a in ('none',) + ATTACKS:
                    fv = chan.feat(attack(xv, a, extra.get(a)), hidden)
                    Y.append(((fv - base[a]) / (0.035 * zn).double()[:, None]).cpu())
        print('design', start + CH, flush=True)
    f_none, deltas, Y = torch.cat(f_none), torch.cat(deltas), torch.cat(Y)
    mu = f_none.mean(0); S_nat = torch.cov(f_none.T); S_att = deltas.T @ deltas / len(deltas)
    Gamma = Y.T @ Y / len(Y) * z0[0].numel()
    ev, U = torch.linalg.eigh(S_nat); U = U[:, -K_SUB:]
    Nk = U.T @ (S_nat + S_att) @ U; Nk = Nk + RIDGE * Nk.diagonal().mean() * torch.eye(K_SUB, dtype=torch.double)
    Gk = U.T @ Gamma @ U
    L = torch.linalg.cholesky(Nk); Li = torch.linalg.inv(L)
    lam, V = torch.linalg.eigh(Li @ Gk @ Li.T)
    W = U @ (Li.T @ V[:, -32:]).flip(1); lam = lam[-32:].flip(0)
    old = model.carrier; B = (old.basis / (old.sigmas + 1e-8)).double().cpu()
    ratio = lambda X: ((X.T @ Gamma @ X).diagonal() / (X.T @ (S_nat + S_att) @ X).diagonal())
    att_frac = lambda X: ((X.T @ S_att @ X).diagonal() / (X.T @ S_nat @ X).diagonal())
    rep['design'] = {'n_images': N_DESIGN, 'probe_vectors': len(Y), 'k_sub': K_SUB,
                     'gain_over_noise_new': ratio(W).tolist(), 'gain_over_noise_old': ratio(B).sort(descending=True).values.tolist(),
                     'attack_over_natural_var_new': att_frac(W).tolist(), 'attack_over_natural_var_old': att_frac(B).tolist(),
                     'mean_gain_ratio_new_over_old': float(ratio(W).mean() / ratio(B).mean()),
                     'min_gain_ratio_new_over_old': float(ratio(W).min() / ratio(B).min())}
    print('DESIGN', json.dumps({k: (v if not isinstance(v, list) else [round(x, 3) for x in v[:32]]) for k, v in rep['design'].items()}), flush=True)
    torch.save({'mean': mu, 'W': W, 'lam': lam}, OUT / 'carrier_new.pt')
    return mu.float().cuda(), W.float().cuda()


# ---------------------------------------------------------------- embedding (latent path, generic coordinates)
def exact_gram(coords, z, hidden):
    zg = z.detach().float().requires_grad_(True); q = coords(zg, hidden)
    J = torch.stack([torch.autograd.grad(q[:, j].sum(), zg, retain_graph=j < 31)[0] for j in range(32)], 1).flatten(2)
    return J @ J.transpose(1, 2)


def plain(coords, s, z0, hidden, eta=4.0):
    zg = z0.detach().float().requires_grad_(True); q = coords(zg, hidden)
    g, = torch.autograd.grad((q * s).sum(), zg)
    return (zg + eta * g / g.flatten(1).norm(dim=1).view(-1, 1, 1, 1)).detach()


def amortized(coords, s, z0, hidden, Gb, m, K, secant):
    n = len(z0); Bm = Gb.expand(n, 32, 32).clone(); z = z0.detach().clone().float(); out, prev = {}, None
    for k in range(1, K + 1):
        zg = z.detach().requires_grad_(True); q = coords(zg, hidden); qd = q.detach()
        if secant and prev is not None:
            s_, y = prev[0], qd - prev[1]
            sy = (s_ * y).sum(-1); Bs = (Bm @ s_[..., None])[..., 0]; sBs = (s_ * Bs).sum(-1)
            ok = (sy > 1e-6 * s_.norm(dim=-1) * y.norm(dim=-1)) & (sBs > 0)
            Bm = Bm + ok.float()[:, None, None] * (-Bs[:, :, None] * Bs[:, None, :] / sBs.clamp_min(1e-12)[:, None, None]
                                                    + y[:, :, None] * y[:, None, :] / sy.clamp_min(1e-12)[:, None, None])
        r = s * (m - s * qd).clamp_min(0)
        w = torch.linalg.solve(Bm + LAM * Bm.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * I32, r[..., None])[..., 0]
        g, = torch.autograd.grad((q * w).sum(), zg)
        with torch.no_grad():
            gg = g.flatten(1).square().sum(-1)
            if k == 1 and secant:
                wBw = (w * (Bm @ w[..., None])[..., 0]).sum(-1)
                Bm = Bm * torch.where(wBw > 0, gg / wBw.clamp_min(1e-12), torch.ones_like(gg))[:, None, None]
            alpha = ((w * r).sum(-1) / gg.clamp_min(1e-30)).clamp(0, 4)
            z = (z + alpha.view(-1, 1, 1, 1) * g).detach()
        prev = (alpha[:, None] * w, qd); out[k] = z
    return out


def metrics(Q, rng):
    ok = Q > 0; fkr = {}
    for g in (4, 16):
        fkr[g] = float(np.mean([(Q[rng.choice(len(Q), g, replace=False)].mean(0) > 0).all() for _ in range(1000)]))
    return {'BA': float(ok.mean()), 'bit24': float((ok.sum(1) >= 24).mean()), 'bit32': float((ok.sum(1) == 32).mean()),
            'min_bit_acc': float(ok.mean(0).min()), 'min_mean_shift': float(Q.mean(0).min()), 'FKR_g4': fkr[4], 'FKR_g16': fkr[16]}


def main():
    global BLUR
    t0 = time.monotonic(); OUT.mkdir(parents=True, exist_ok=True); BLUR = blur_op(2.0)
    import lpips
    model = M.Injector(); M.use_reader(model); chan = Chan(model); ext = model.ext
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)
    rep = {'note': 'pilot 5: channel-matched carrier, go/no-go'}
    torch.manual_seed(0)
    mu, W = design(model, chan, rep)
    rep['design_seconds'] = round(time.monotonic() - t0, 1)
    old = model.carrier
    key_new = torch.from_numpy(np.random.default_rng(0).choice([-1.0, 1.0], 32)).float().cuda()
    carriers = {'old': (lambda f: old.coordinates(f.float()), old.signs),
                'new': (lambda f: (f.float() - mu) @ W, key_new)}
    rows = M.rows_of('validation')[:N_EVAL]; seeds = model.seeds(rows); rng = np.random.default_rng(0)
    Z, H, X0 = [], [], []
    for start in range(0, N_EVAL, CH):
        pr = [r['text'] for r in rows[start:start + CH]]
        z0 = model.denoise(pr, seeds[start:start + CH]).float(); Z.append(z0); H.append(model.ext.text(pr)); X0.append(chan.decode(z0))
    rep['carriers'] = {}
    for name, (cf, s) in carriers.items():
        coords = lambda z, h: cf(ext._latent_features(z, h))
        r = {}
        # ---- per-image Gram on the latent path
        G = torch.cat([exact_gram(coords, Z[i][:CH], H[i][:CH]) for i in range(N_GRAM // CH)])
        Gb = G.mean(0); resp = s[None] * (G @ s)
        dg = G.diagonal(dim1=1, dim2=2)
        r['gram'] = {'eig_mean': torch.linalg.eigvalsh(Gb).tolist(), 'cond_mean': float(torch.linalg.cond(Gb)),
                     'offdiag_over_diag': float(((G - torch.diag_embed(dg)).flatten(1).norm(dim=1) / dg.norm(dim=1)).mean()),
                     'sign_safe_images': float((resp > 0).all(1).float().mean()), 'sign_safe_bits': float((resp > 0).float().mean()),
                     'rel_dev_from_mean': float(((G - Gb).flatten(1).norm(dim=1) / Gb.norm()).mean())}
        # NOTE: Gb is estimated on the first 48 held-out images and reused below (mild optimism, equal for both carriers).
        # ---- clean coordinates under real attacks
        qc = {a: torch.cat([cf(chan.feat(attack(X0[i], a), H[i])) for i in range(len(Z))]) for a in ('none',) + ATTACKS}
        std = qc['none'].std(0)
        r['clean'] = {'std_mean': float(std.mean()), 'bias_over_std': {a: {'mean_abs': float(((qc[a] - qc['none']).mean(0) / std).abs().mean()),
                      'max_abs': float(((qc[a] - qc['none']).mean(0) / std).abs().max()),
                      'noise_over_std': float(((qc[a] - qc['none']).std(0) / std).mean())} for a in ATTACKS}}
        # ---- embedding variants
        r['variants'] = {}
        variants = {'plain_eta4': lambda z, h: plain(coords, s, z, h),
                    'gn1_m1': lambda z, h: amortized(coords, s, z, h, Gb, 1.0, 1, False)[1],
                    'secant3_m1': lambda z, h: amortized(coords, s, z, h, Gb, 1.0, 3, True)[3],
                    'secant5_m1': lambda z, h: amortized(coords, s, z, h, Gb, 1.0, 5, True)[5]}
        for vn, fn in variants.items():
            qs = {a: [] for a in ('none',) + ATTACKS}; lp, rel = [], []
            for i in range(len(Z)):
                z = fn(Z[i], H[i]); x = chan.decode(z)
                rel.append(((z - Z[i]).flatten(1).norm(dim=1) / Z[i].flatten(1).norm(dim=1)).cpu())
                with torch.no_grad():
                    lp.append(torch.cat([net(x[j:j + 8], X0[i][j:j + 8]).flatten() for j in range(0, len(x), 8)]).cpu())
                for a in qs:
                    qs[a].append((cf(chan.feat(attack(x, a), H[i])) * s).cpu().numpy())
            row = {'lpips': float(torch.cat(lp).mean()), 'relnorm': float(torch.cat(rel).mean())}
            row.update({a: metrics(np.concatenate(v), rng) for a, v in qs.items()})
            r['variants'][vn] = row
            print('VAR', name, vn, json.dumps({a: ({k: round(v[k], 3) for k in ('BA', 'bit24', 'bit32', 'FKR_g4', 'FKR_g16')} if isinstance(v, dict) else round(v, 4))
                                                for a, v in row.items()}), flush=True)
        rep['carriers'][name] = r
        print('CARRIER', name, json.dumps({'gram': {k: v for k, v in r['gram'].items() if k != 'eig_mean'}, 'clean': r['clean']}), flush=True)
        write_json(OUT / 'cm.json', rep)
    print('CM DONE', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
