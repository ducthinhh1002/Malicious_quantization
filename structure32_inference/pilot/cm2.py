"""Pilot 6 (.21): channel-matched carrier + joint diagonalization, margin sweep, 7 real attacks.

Design (train prompts): same statistics as cm.py (S_nat, S_att, Gamma over the attacked channel; K_SUB = 256 PCA subspace),
plus exact per-image latent-path Grams in the subspace, Kt_i = U^T J_i J_i^T U (256 backward per image, 64 images).
Carrier W = U L^-T V, L L^T = U^T (S_nat + S_att) U + ridge, V in Stiefel(256, 32), maximizing
    mean_j log (V^T Gt V)_jj  -  beta * mean_i mean_{j != k} C_ijk^2 / (C_ijj C_ikk),   C_i = V^T Ct_i V
(Gt, Ct_i whitened by L). beta = 0 is the cm.py carrier (top-32 generalized eigenvectors), used as the initialization.
Eval: validation prompts 0..95. Preconditioner G_bar per carrier from exact Grams of validation 160..191 (disjoint).
Embedding on the latent path: GN-1 (1F+1B), secant 3 / 5 steps; margins 1, 1.5, 2, 2.5, 3.
Channel: decode -> RGB8 PNG-equivalent -> PIL attack (as eot.py / broyden.py) -> VAE encode -> reader -> carrier.
Writes only under /var/lib/structure32_inference_broyden/cm2.
"""
import io, json, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageEnhance, ImageFilter
import method as M
import cm as C
from common import write_json

OUT = Path('/var/lib/structure32_inference_broyden/cm2'); CH = 16
N_KT, BETAS, MARGINS = 64, (0.0, 1.0, 3.0, 10.0), (1.0, 1.5, 2.0, 2.5, 3.0)
N_EVAL, GB_START, GB_N = 96, 160, 32
ATTACKS = ('jpeg50', 'jpeg30', 'blur2', 'resize50', 'noise0.05', 'bright1.3', 'crop90')


def design_stats(model, chan):
    """cm.design, but keeping the statistics."""
    f = OUT / 'design_stats.pt'
    if f.exists():
        return torch.load(f, weights_only=False)
    rows = M.rows_of('train')[:C.N_DESIGN]; seeds = model.seeds(rows); f_none, deltas, Y = [], [], []
    for start in range(0, C.N_DESIGN, CH):
        pr = [r['text'] for r in rows[start:start + CH]]
        z0 = model.denoise(pr, seeds[start:start + CH]).float(); hidden = model.ext.text(pr)
        x0 = chan.decode(z0); f0 = chan.feat(x0, hidden); f_none.append(f0.cpu())
        extra = {'jpeg50': C.jpeg_tensor(x0) - x0, 'noise0.05': 0.1 * torch.randn_like(x0)}
        base = {'none': f0}
        for a in C.ATTACKS:
            base[a] = chan.feat(C.attack(x0, a, extra.get(a)) if a == 'noise0.05' else C.attack(x0, a), hidden)
            deltas.append((base[a] - f0).cpu())
        if start < C.N_PROBE_IMG:
            zn = z0.flatten(1).norm(dim=1)
            for _ in range(C.PROBES):
                v = torch.randn_like(z0); d = v / v.flatten(1).norm(dim=1).view(-1, 1, 1, 1) * (0.035 * zn).view(-1, 1, 1, 1)
                xv = chan.decode(z0 + d)
                for a in ('none',) + C.ATTACKS:
                    Y.append(((chan.feat(C.attack(xv, a, extra.get(a)), hidden) - base[a]) / (0.035 * zn).double()[:, None]).cpu())
        print('design', start + CH, flush=True)
    f_none, deltas, Y = torch.cat(f_none), torch.cat(deltas), torch.cat(Y)
    st = {'mu': f_none.mean(0), 'S_nat': torch.cov(f_none.T), 'S_att': deltas.T @ deltas / len(deltas),
          'Gamma': Y.T @ Y / len(Y) * z0[0].numel()}
    torch.save(st, f)
    return st


def subspace_grams(model, U):
    """Exact Kt_i = U^T J_i J_i^T U on the latent path, train prompts 0..N_KT-1."""
    f = OUT / 'subspace_grams.pt'
    if f.exists():
        return torch.load(f, weights_only=False)
    rows = M.rows_of('train')[:N_KT]; seeds = model.seeds(rows); Uc = U.float().cuda(); out = []
    for start in range(0, N_KT, CH):
        pr = [r['text'] for r in rows[start:start + CH]]
        z0 = model.denoise(pr, seeds[start:start + CH]).float(); hidden = model.ext.text(pr)
        zg = z0.detach().requires_grad_(True); p = model.ext._latent_features(zg, hidden).float() @ Uc
        A = torch.stack([torch.autograd.grad(p[:, j].sum(), zg, retain_graph=j < Uc.shape[1] - 1)[0].flatten(1)
                         for j in range(Uc.shape[1])], 1)
        out.append((A @ A.transpose(1, 2)).double().cpu()); del A
        print('subspace gram', start + CH, flush=True)
    Kt = torch.cat(out); torch.save(Kt, f)
    return Kt


def joint_carriers(st, Kt, rep):
    S_nat, S_att, Gamma = st['S_nat'], st['S_att'], st['Gamma']
    _, U = torch.linalg.eigh(S_nat); U = U[:, -C.K_SUB:]
    N = U.T @ (S_nat + S_att) @ U; N = N + C.RIDGE * N.diagonal().mean() * torch.eye(C.K_SUB, dtype=torch.double)
    Li = torch.linalg.inv(torch.linalg.cholesky(N))
    Gt = (Li @ U.T @ Gamma @ U @ Li.T).cuda(); Ct = (Li[None] @ Kt @ Li.T[None]).cuda()
    _, V0 = torch.linalg.eigh(Gt); V0 = V0[:, -32:].flip(1)

    def parts(V):
        g = (V.T @ Gt @ V).diagonal()
        Ci = V.T[None] @ Ct @ V[None]; d = Ci.diagonal(dim1=1, dim2=2)
        off = (Ci.square() / (d[:, :, None] * d[:, None, :])).sum((1, 2)) - 32
        return g, off / (32 * 31)

    carriers = {}
    for beta in BETAS:
        P = V0.clone().requires_grad_(True); opt = torch.optim.Adam([P], lr=3e-3)
        for it in range(3000 if beta > 0 else 0):
            V, _ = torch.linalg.qr(P); g, off = parts(V)
            loss = -g.log().mean() + beta * off.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            V, _ = torch.linalg.qr(P); g, off = parts(V)
            g0, off0 = parts(V0)
        W = (U @ Li.T @ V.cpu()).float()
        carriers[f'beta{beta:g}'] = (st['mu'].float(), W)
        rep['design'][f'beta{beta:g}'] = {'gain_geomean_rel_beta0': float((g.log().mean() - g0.log().mean()).exp()),
                                         'gain_min_rel_beta0': float(g.min() / g0.min()),
                                         'offdiag_design': float(off.mean()), 'offdiag_design_beta0': float(off0.mean())}
        print('JD', beta, json.dumps(rep['design'][f'beta{beta:g}']), flush=True)
    torch.save({k: {'mu': v[0], 'W': v[1]} for k, v in carriers.items()}, OUT / 'carriers.pt')
    return carriers


# ---------------------------------------------------------------- real attacks (PIL), as eot.py
def pil_attack(img, name, rng):
    if name in ('jpeg50', 'jpeg30'):
        b = io.BytesIO(); img.save(b, 'JPEG', quality=int(name[4:])); b.seek(0); return Image.open(b).convert('RGB')
    if name == 'blur2':
        return img.filter(ImageFilter.GaussianBlur(2))
    if name == 'resize50':
        return img.resize((256, 256), Image.BICUBIC).resize((512, 512), Image.BICUBIC)
    if name == 'bright1.3':
        return ImageEnhance.Brightness(img).enhance(1.3)
    if name == 'crop90':
        return img.crop((26, 26, 486, 486)).resize((512, 512), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float64) + rng.normal(0, 0.05 * 255, (512, 512, 3))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def to_pil(x):
    return [Image.fromarray(a) for a in ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()]


def from_pil(images):
    return torch.stack([torch.from_numpy(np.array(i, copy=True)).permute(2, 0, 1) for i in images]).cuda().float() / 127.5 - 1


def main():
    t0 = time.monotonic(); OUT.mkdir(parents=True, exist_ok=True); C.BLUR = C.blur_op(2.0)
    import lpips
    model = M.Injector(); M.use_reader(model); chan = C.Chan(model); ext = model.ext
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)
    rep = {'note': 'pilot 6: channel-matched carrier + joint diagonalization, margin sweep', 'design': {}}
    torch.manual_seed(0)
    st = design_stats(model, chan)
    _, U = torch.linalg.eigh(st['S_nat']); U = U[:, -C.K_SUB:]
    Kt = subspace_grams(model, U)
    carriers = joint_carriers(st, Kt, rep)
    rep['design_seconds'] = round(time.monotonic() - t0, 1); write_json(OUT / 'cm2.json', rep)
    key = torch.from_numpy(np.random.default_rng(0).choice([-1.0, 1.0], 32)).float().cuda()
    vrows = M.rows_of('validation'); seeds = model.seeds(vrows)

    def batch(lo, hi):
        Z, H, X = [], [], []
        for s0 in range(lo, hi, CH):
            pr = [r['text'] for r in vrows[s0:s0 + CH]]
            z0 = model.denoise(pr, seeds[s0:s0 + CH]).float(); Z.append(z0); H.append(model.ext.text(pr)); X.append(chan.decode(z0))
        return Z, H, X
    Zg, Hg, _ = batch(GB_START, GB_START + GB_N)
    Z, H, X0 = batch(0, N_EVAL)
    rng = np.random.default_rng(0); rep['carriers'] = {}
    for cname, (mu, W) in carriers.items():
        mu, W = mu.cuda(), W.cuda()
        cf = lambda f: (f.float() - mu) @ W
        coords = lambda z, h: cf(ext._latent_features(z, h))
        Gb = torch.cat([C.exact_gram(coords, Zg[i], Hg[i]) for i in range(len(Zg))]).mean(0)
        G = torch.cat([C.exact_gram(coords, Z[i], H[i]) for i in range(3)])         # held-out diagnostics (48 images)
        d = G.diagonal(dim1=1, dim2=2); resp = key[None] * (G @ key)
        r = {'gram_heldout': {'offdiag_scaleinv': float(((G.square() / (d[:, :, None] * d[:, None, :])).sum((1, 2)) - 32).mean() / (32 * 31)),
                              'cond_mean': float(torch.linalg.cond(G.mean(0))), 'sign_safe_images': float((resp > 0).all(1).float().mean()),
                              'sign_safe_bits': float((resp > 0).float().mean())}, 'variants': {}}
        print('GRAM', cname, json.dumps(r['gram_heldout']), flush=True)
        for steps in (1, 3, 5):
            for m in MARGINS:
                vn = f'{"gn1" if steps == 1 else f"secant{steps}"}_m{m:g}'
                qs = {a: [] for a in ('none',) + ATTACKS}; lp = []
                for i in range(len(Z)):
                    z = C.amortized(coords, key, Z[i], H[i], Gb, m, steps, steps > 1)[steps]
                    x = chan.decode(z)
                    with torch.no_grad():
                        lp.append(torch.cat([net(x[j:j + 8], X0[i][j:j + 8]).flatten() for j in range(0, len(x), 8)]).cpu())
                    ims = to_pil(x)
                    for a in qs:
                        xa = x if a == 'none' else from_pil([pil_attack(im, a, rng) for im in ims])
                        qs[a].append((cf(chan.feat(xa, H[i])) * key).cpu().numpy())
                row = {'lpips': float(torch.cat(lp).mean())}
                row.update({a: C.metrics(np.concatenate(v), rng) for a, v in qs.items()})
                r['variants'][vn] = row
                print('VAR', cname, vn, json.dumps({a: ({k: round(v[k], 3) for k in ('bit24', 'bit32', 'FKR_g16')} if isinstance(v, dict) else round(v, 4))
                                                     for a, v in row.items()}), flush=True)
                rep['carriers'][cname] = r; write_json(OUT / 'cm2.json', rep)
    print('CM2 DONE', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
