"""Pilot 4 (server .21): amortized Gauss-Newton with per-image secant (BFGS) updates of the 32x32 Gram estimate.

Per image, K steps on the final latent of clean SD2.1, each costing exactly 1 reader forward + 1 reader backward:
    q = coords(z)                                   (forward; for k > 1 it also yields the secant pair of step k-1)
    if k > 1:  s = alpha_{k-1} w_{k-1},  y = q - q_{k-1}  (y ~ J dz = alpha J J^T w = G s);  BFGS update of B if s.y > 0
    r = s_key * max(m - s_key * q, 0)               (per-bit margin target, only violated bits)
    w = (B + lam * mean diag(B) I)^-1 r
    g = J^T w                                       (backward of (q . w))
    k = 1: B <- (||g||^2 / w^T B w) B              (exact per-image curvature along w: w^T G w = ||g||^2)
    alpha = clamp(w.r / ||g||^2, 0, 4);  z <- z + alpha g
B starts at G_bar (mean Gram of validation images 160..199, from the .23 pilot). No extra pass beyond Inject-1 per step.
Compared in the same run: Inject-1 (eta 4), the same amortized step without the secant update, exact GN (3 steps,
32 backward per step). Eval: validation prompts 0..159 (disjoint from the Gram images), PNG verifier, 4 attacks, timing.
Writes only under /var/lib/structure32_inference_broyden.
"""
import io, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageFilter
import method as M
from common import write_json, image_name

OUT = Path('/var/lib/structure32_inference_broyden'); N, CH, LAM = 160, 16, 0.05
I32 = torch.eye(32, device='cuda')


def coords(model, z, hidden):
    return model.carrier.coordinates(model.ext._latent_features(z, hidden))


def residual(model, q, m):
    s = model.signs
    return s * (m - s * q).clamp_min(0)


def amortized(model, z0, hidden, Gb, m, K, secant):
    """K steps; returns {k: z_k}, residual history, number of accepted secant updates."""
    n = len(z0); B = Gb.expand(n, 32, 32).clone(); z = z0.detach().clone().float()
    out, hist, prev, accepted = {}, [], None, 0
    for k in range(1, K + 1):
        zg = z.detach().requires_grad_(True); q = coords(model, zg, hidden)
        qd = q.detach()
        if secant and prev is not None:
            s_, y = prev[0], qd - prev[1]
            sy = (s_ * y).sum(-1); Bs = (B @ s_[..., None])[..., 0]; sBs = (s_ * Bs).sum(-1)
            ok = (sy > 1e-6 * s_.norm(dim=-1) * y.norm(dim=-1)) & (sBs > 0)
            upd = -Bs[:, :, None] * Bs[:, None, :] / sBs.clamp_min(1e-12)[:, None, None] \
                  + y[:, :, None] * y[:, None, :] / sy.clamp_min(1e-12)[:, None, None]
            B = B + ok.float()[:, None, None] * upd; accepted += int(ok.sum())
        r = residual(model, qd, m); hist.append(r.square().mean(-1))
        damp = LAM * B.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * I32
        w = torch.linalg.solve(B + damp, r[..., None])[..., 0]
        g, = torch.autograd.grad((q * w).sum(), zg)
        with torch.no_grad():
            gg = g.flatten(1).square().sum(-1)
            if k == 1 and secant:
                wBw = (w * (B @ w[..., None])[..., 0]).sum(-1)
                B = B * torch.where(wBw > 0, gg / wBw.clamp_min(1e-12), torch.ones_like(gg))[:, None, None]
            alpha = ((w * r).sum(-1) / gg.clamp_min(1e-30)).clamp(0, 4)
            z = (z + alpha.view(-1, 1, 1, 1) * g).detach()
        prev = (alpha[:, None] * w, qd); out[k] = z
    return out, torch.stack(hist, 1), accepted


def exact_gn(model, z0, hidden, m, K):
    z = z0.detach().clone().float(); out = {}
    for k in range(1, K + 1):
        zg = z.detach().requires_grad_(True); q = coords(model, zg, hidden)
        J = torch.stack([torch.autograd.grad(q[:, j].sum(), zg, retain_graph=j < 31)[0] for j in range(32)], 1)
        Jf = J.flatten(2); G = Jf @ Jf.transpose(1, 2)
        r = residual(model, q.detach(), m)
        w = torch.linalg.solve(G + LAM * G.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * I32, r[..., None])[..., 0]
        z = (z + (J * w[:, :, None, None, None]).sum(1)).detach(); out[k] = z; del J
    return out


def metrics(Q, tau):
    return {'BA': float((Q > 0).mean()), 'bit24': float(((Q > 0).sum(1) >= 24).mean()),
            'bit32': float(((Q > 0).sum(1) == 32).mean()), 'tpr_tau': float((Q.mean(1) >= tau).mean()),
            'min_bit_acc': float((Q > 0).mean(0).min()), 'neg_bits': int((Q.mean(0) < 0).sum())}


def attack(img, name, rng):
    if name == 'jpeg50':
        b = io.BytesIO(); img.save(b, 'JPEG', quality=50); b.seek(0); return Image.open(b).convert('RGB')
    if name == 'blur2':
        return img.filter(ImageFilter.GaussianBlur(2))
    if name == 'resize50':
        return img.resize((256, 256), Image.BICUBIC).resize((512, 512), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float64) + rng.normal(0, 0.05 * 255, (512, 512, 3))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def main():
    t_start = time.monotonic(); OUT.mkdir(parents=True, exist_ok=True)
    model = M.Injector(); M.use_reader(model)
    s = model.signs; sn = s.cpu().numpy().astype(np.float64); tau = model.tau
    Gb = torch.from_numpy(np.load(OUT / 'gram_mean_sigma0.npy')).cuda().float()
    rows = M.rows_of('validation')[:N]; seeds = model.seeds(rows)
    rel, timing, hist, acc = {}, {}, {}, {}

    def keep(name, z, z0, start):
        rel.setdefault(name, []).append(((z - z0.float()).flatten(1).norm(dim=1) / z0.float().flatten(1).norm(dim=1)).cpu().numpy())
        M.save_pngs(model.decode(z), OUT / 'img' / name, start)

    def timed(name, fn):
        torch.cuda.synchronize(); a = time.monotonic(); r = fn(); torch.cuda.synchronize()
        timing.setdefault(name, []).append(time.monotonic() - a); return r

    for start in range(0, N, CH):
        pr = [r['text'] for r in rows[start:start + CH]]
        z0 = timed('denoise50', lambda: model.denoise(pr, seeds[start:start + CH]))
        hidden = model.ext.text(pr)
        M.save_pngs(model.decode(z0), OUT / 'img/clean', start)
        keep('inject1_eta4', timed('inject1_eta4', lambda: model.inject(z0, pr, 1, 4.0)[0][1]), z0, start)
        for tag, m, secant, ks in (('bfgs_m1', 1.0, True, (1, 2, 3, 4, 5)), ('amort_m1', 1.0, False, (3, 5)),
                                   ('bfgs_m1.5', 1.5, True, (3, 5))):
            st, h, a = timed(tag + '_K5', lambda: amortized(model, z0, hidden, Gb, m, 5, secant))
            hist.setdefault(tag, []).append(h.cpu().numpy()); acc[tag] = acc.get(tag, 0) + a
            for k in ks:
                keep(f'{tag}_k{k}', st[k], z0, start)
        st = timed('exact_gn_m1_K3', lambda: exact_gn(model, z0, hidden, 1.0, 3)); keep('exact_gn_m1_k3', st[3], z0, start)
        print('chunk', start, round(time.monotonic() - t_start, 1), flush=True)
    per_image = {k: float(np.sum(v) / N) for k, v in timing.items()}
    rep = {'note': 'pilot 4 on .21, validation prompts 0..159', 'N': N, 'lam': LAM, 'seconds_per_image': per_image,
           'relative_to_denoise50': {k: v / per_image['denoise50'] for k, v in per_image.items()},
           'residual_per_step': {k: np.concatenate(v).mean(0).tolist() for k, v in hist.items()},
           'secant_updates_accepted': acc, 'variants': {}}
    print('TIMING', json.dumps(rep['seconds_per_image']), flush=True)
    print('RESIDUAL', json.dumps(rep['residual_per_step']), flush=True)
    rng = np.random.default_rng(0)
    main_names = ('inject1_eta4', 'bfgs_m1_k3', 'bfgs_m1_k5', 'amort_m1_k3', 'exact_gn_m1_k3', 'bfgs_m1.5_k3', 'bfgs_m1.5_k5')
    for name in ['clean'] + sorted(rel):
        folder = OUT / 'img' / name; row = {}
        if name != 'clean':
            lp, ps = M.quality(folder, OUT / 'img/clean', N, OUT / f'quality/{name}.npz')
            row.update(lpips=float(lp.mean()), psnr=float(ps.mean()), relnorm=float(np.concatenate(rel[name]).mean()))
        row['none'] = metrics(M.verifier_coordinates(folder, rows, OUT / f'scores/{name}_none.npz') * sn, tau)
        if name in main_names or name == 'clean':
            for att in ('jpeg50', 'blur2', 'resize50', 'noise0.05'):
                dst = OUT / 'att' / name / att; dst.mkdir(parents=True, exist_ok=True)
                for i in range(N):
                    with Image.open(folder / image_name(i)) as im:
                        attack(im.convert('RGB'), att, rng).save(dst / image_name(i))
                row[att] = metrics(M.verifier_coordinates(dst, rows, OUT / f'scores/{name}_{att}.npz') * sn, tau)
        rep['variants'][name] = row
        print('VAR', name, json.dumps({a: ({k: round(v[k], 3) for k in ('BA', 'bit24', 'bit32')} if isinstance(v, dict) else round(v, 4))
                                       for a, v in row.items()}), flush=True)
        write_json(OUT / 'broyden.json', rep)
    print('BROYDEN DONE', round(time.monotonic() - t_start, 1), flush=True)


if __name__ == '__main__':
    main()
