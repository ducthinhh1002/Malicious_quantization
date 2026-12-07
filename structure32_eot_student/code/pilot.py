"""Exploratory pilot (validation prompts only; test set untouched). Writes only under /var/lib/structure32_inference/pilot.
1) Jacobian Gram matrix of the 32 carrier coordinates w.r.t. the final latent (validation images 160..199).
2) Variants on validation images 0..159: additive vs per-bit hinge target, plain gradient vs amortized Gauss-Newton,
   Euclidean vs low-pass metric. Compared with the saved Inject-1 (eta=4) images of the same prompts.
"""
import io, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageFilter
import method as M
from common import write_json, image_name

OUT = Path('/var/lib/structure32_inference/pilot'); VAL = M.RUN / 'validation'
N_EVAL, N_EST0, LAM, CH = 96, 160, 0.05, 16
I32 = torch.eye(32, device='cuda')


def blur_op(sigma):
    if not sigma:
        return lambda x: x
    r = int(3 * sigma + 0.5); t = torch.arange(-r, r + 1, device='cuda', dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k /= k.sum()
    def op(x):
        c = x.shape[1]
        x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, r), groups=c)
        return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(r, 0), groups=c)
    return op


def jacobian(model, z, hidden):
    z = z.detach().float().requires_grad_(True)
    q = model.carrier.coordinates(model.ext._latent_features(z, hidden))
    rows = []
    for j in range(32):
        g, = torch.autograd.grad(q[:, j].sum(), z, retain_graph=j < 31)
        rows.append(g)
    return q.detach(), torch.stack(rows, 1)


def gram(J, op):
    KJ = op(J.flatten(0, 1)).view_as(J).flatten(2)
    return KJ @ KJ.transpose(1, 2)


def resid(q, s, m, q_target):
    return q_target - q if q_target is not None else s * (m - s * q).clamp_min(0)


def gn(model, z0, hidden, P, op, K, m=None, additive=False, exact=False, ls=False):
    s = model.signs; z = z0.detach().clone().float(); out, hist, rho = {}, [], None
    with torch.no_grad():
        q0 = model.coordinates(z, hidden)
    qt = None
    if additive:
        a = (model.target - (q0 * s).mean(-1)).clamp_min(0); qt = q0 + a[:, None] * s[None]
    for k in range(1, K + 1):
        if exact:
            q, J = jacobian(model, z, hidden); G = gram(J, op)
            if k == 1:
                rho = torch.linalg.eigvals(I32 - G @ P).abs().max(-1).values
            r = resid(q, s, m, qt)
            w = torch.linalg.solve(G + LAM * G.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * I32, r[..., None])[..., 0]
            delta = op(op((J * w[:, :, None, None, None]).sum(1)))
        else:
            zg = z.detach().clone().requires_grad_(True); q = model.coordinates(zg, hidden)
            r = resid(q.detach(), s, m, qt); w = r @ P
            g, = torch.autograd.grad((q * w).sum(), zg); delta = op(op(g)).detach(); q = q.detach()
            if ls:   # exact secant step length from one extra forward pass
                with torch.no_grad():
                    d = model.coordinates(z + delta, hidden) - q
                delta = delta * ((r * d).sum(-1) / d.square().sum(-1).clamp_min(1e-12)).clamp(0, 1).view(-1, 1, 1, 1)
        hist.append(r.square().mean(-1))
        z = (z.detach() + delta).detach().clone(); out[k] = z
    return out, torch.stack(hist, 1), rho


def gd_hinge(model, z0, hidden, K, m, eta):
    s = model.signs; z = z0.detach().clone().float(); out = {}
    for k in range(1, K + 1):
        zg = z.detach().clone().requires_grad_(True)
        loss = (m - s * model.coordinates(zg, hidden)).clamp_min(0).square().mean()
        g, = torch.autograd.grad(loss, zg)
        z = (z - eta * g / g.flatten(1).norm(dim=1).clamp_min(1e-30).view(-1, 1, 1, 1)).detach(); out[k] = z
    return out


def metrics(Q, tau):
    return {'score': float(Q.mean()), 'BA': float((Q > 0).mean()), 'bit24': float(((Q > 0).sum(1) >= 24).mean()),
            'bit32': float(((Q > 0).sum(1) == 32).mean()), 'tpr_tau': float((Q.mean(1) >= tau).mean()),
            'min_bit_mean': float(Q.mean(0).min()), 'neg_bits': int((Q.mean(0) < 0).sum()),
            'min_bit_acc': float((Q > 0).mean(0).min())}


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
    OUT.mkdir(parents=True, exist_ok=True)
    model = M.Injector(); M.use_reader(model)
    rows = M.rows_of('validation'); seeds = model.seeds(rows)
    s = model.signs; sn = s.cpu().numpy().astype(np.float64); tau = model.tau
    SIG = (0, 1.0, 2.0); ops = {g: blur_op(g) for g in SIG}
    rep = {'note': 'exploratory pilot, validation prompts only', 'lam': LAM}
    # ---- 1) Gram
    t0 = time.monotonic(); Gs = {g: [] for g in SIG}
    for start in range(N_EST0, len(rows), CH):
        b = rows[start:start + CH]; pr = [r['text'] for r in b]
        z0 = model.denoise(pr, seeds[start:start + len(b)]); hidden = model.ext.text(pr)
        _, J = jacobian(model, z0, hidden)
        for g in SIG:
            Gs[g].append(gram(J, ops[g]))
        del J
    P = {}
    saved = M.merged(VAL)
    obs = ((saved['eta0.25_latent_k1'] - saved['latent_z0']) * sn).mean(0)
    for g in SIG:
        Gi = torch.cat(Gs[g]); Gb = Gi.mean(0); ev = torch.linalg.eigvalsh(Gb)
        P[g] = torch.linalg.inv(Gb + LAM * Gb.diagonal().mean() * I32)
        pred = (s * (Gb @ s)).cpu().numpy()
        predi = (s[None] * (Gi @ s)).cpu().numpy()
        rep[f'gram_sigma{g:g}'] = {
            'n': len(Gi), 'eig_min': float(ev[0]), 'eig_max': float(ev[-1]), 'cond': float(ev[-1] / ev[0]),
            'eigs': ev.tolist(), 'diag_min': float(Gb.diagonal().min()), 'diag_max': float(Gb.diagonal().max()),
            'uniform_request_response_signed': (pred / np.abs(pred).mean()).round(3).tolist(),
            'neg_bits_predicted': np.where(pred < 0)[0].tolist(),
            'frac_images_neg_13_15_16_30': (predi[:, [13, 15, 16, 30]] < 0).mean(0).round(3).tolist(),
            'corr_with_observed_shift_eta0.25': float(np.corrcoef(pred, obs)[0, 1]),
            'rel_dev_per_image': float(((Gi - Gb).flatten(1).norm(dim=1) / Gb.norm()).mean()),
            'scale_per_image_quantiles': torch.quantile((Gi * Gb).flatten(1).sum(1) / Gb.square().sum(), torch.tensor([0, .1, .5, .9, 1.], device='cuda')).tolist(),
            'rel_dev_after_scaling': float(((Gi - ((Gi * Gb).flatten(1).sum(1) / Gb.square().sum())[:, None, None] * Gb).flatten(1).norm(dim=1) / Gi.flatten(1).norm(dim=1)).mean()),
            'rho_insample_mean': float(torch.linalg.eigvals(I32 - Gi @ P[g]).abs().max(-1).values.mean())}
        print('GRAM', g, json.dumps({k: v for k, v in rep[f'gram_sigma{g:g}'].items() if k != 'eigs'}), flush=True)
        np.save(OUT / f'gram_mean_sigma{g:g}.npy', Gb.cpu().numpy())
    print('gram seconds', round(time.monotonic() - t0, 1), flush=True)
    # ---- 2) variants
    lat, rel, hist, rho = {}, {}, {}, []
    def keep(name, z, z0, hidden, png=True):
        with torch.no_grad():
            lat.setdefault(name, []).append((model.coordinates(z, hidden) * s).cpu().numpy())
        rel.setdefault(name, []).append(((z - z0.float()).flatten(1).norm(dim=1) / z0.float().flatten(1).norm(dim=1)).cpu().numpy())
        if png:
            M.save_pngs(model.decode(z), OUT / 'img' / name, keep.start)
    for start in range(0, N_EVAL, CH):
        keep.start = start
        b = rows[start:start + CH]; pr = [r['text'] for r in b]
        z0 = model.denoise(pr, seeds[start:start + len(b)]); hidden = model.ext.text(pr)
        def run(tag, ks, **kw):
            st, h, r = gn(model, z0, hidden, **kw)
            for k in ks:
                keep(f'{tag}_k{k}', st[k], z0, hidden)
            hist.setdefault(tag, []).append(h.cpu().numpy())
            if r is not None and tag == 'hinge_gnex_m0.5':
                rho.append(r.cpu().numpy())
        st = gd_hinge(model, z0, hidden, 5, 0.5, 0.5); keep('hinge_gd_eta0.5_k5', st[5], z0, hidden)
        run('add_gnex', (3,), P=P[0], op=ops[0], K=3, additive=True, exact=True)
        run('hinge_gnls_m0.5', (1, 3, 5), P=P[0], op=ops[0], K=5, m=0.5, ls=True)
        run('hinge_gnex_m0.5', (1, 2, 3), P=P[0], op=ops[0], K=3, m=0.5, exact=True)
        run('hinge_gnex_m1', (3,), P=P[0], op=ops[0], K=3, m=1.0, exact=True)
        run('hinge_gnex_lp2_m0.5', (3,), P=P[2.0], op=ops[2.0], K=3, m=0.5, exact=True)
        run('hinge_gnex_lp2_m1', (3,), P=P[2.0], op=ops[2.0], K=3, m=1.0, exact=True)
        print('chunk', start, round(time.monotonic() - t0, 1), flush=True)
    rep['rho_heldout'] = {'mean': float(np.concatenate(rho).mean()), 'max': float(np.concatenate(rho).max())}
    rep['residual_per_iter'] = {k: np.concatenate(v).mean(0).tolist() for k, v in hist.items()}
    ev_rows = rows[:N_EVAL]
    qc = np.load(VAL / 'scores/clean.npz')['q'][:N_EVAL] * sn
    qb = np.load(VAL / 'scores/eta4_inject1.npz')['q'][:N_EVAL] * sn
    lb, pb = (np.load(VAL / 'quality/eta4_inject1.npz')[k][:N_EVAL] for k in ('lpips', 'psnr'))
    rep['clean_png'] = metrics(qc, tau)
    rep['variants'] = {'inject1_eta4_saved': {'latent': metrics(saved['eta4_latent_k1'][:N_EVAL] * sn, tau), 'png': metrics(qb, tau),
                                              'relnorm': float(saved['eta4_relnorm_k1'][:N_EVAL].mean()),
                                              'lpips': float(lb.mean()), 'psnr': float(pb.mean())}}
    for name in lat:
        row = {'n': int(sum(len(x) for x in lat[name])), 'latent': metrics(np.concatenate(lat[name]), tau),
               'relnorm': float(np.concatenate(rel[name]).mean())}
        if (OUT / 'img' / name).exists():
            q = M.verifier_coordinates(OUT / 'img' / name, ev_rows, OUT / f'scores/{name}.npz') * sn
            lp, ps = M.quality(OUT / 'img' / name, VAL / 'clean', N_EVAL, OUT / f'quality/{name}.npz')
            row.update(png=metrics(q, tau), lpips=float(lp.mean()), psnr=float(ps.mean()), lpips_p95=float(np.percentile(lp, 95)))
        rep['variants'][name] = row
        print('VAR', name, json.dumps(row), flush=True)
    print('VAR inject1_eta4_saved', json.dumps(rep['variants']['inject1_eta4_saved']), flush=True)
    print('CLEAN', json.dumps(rep['clean_png']), flush=True)
    # ---- 3) four ad-hoc attacks (not the 18-attack suite)
    rng = np.random.default_rng(0); rep['attacks'] = {}
    src = {'clean': VAL / 'clean', 'inject1_eta4_saved': VAL / 'eta4/inject1'}
    src.update({n: OUT / 'img' / n for n in ('hinge_gnex_m0.5_k3', 'hinge_gnex_m1_k3', 'hinge_gnex_lp2_m0.5_k3', 'hinge_gnex_lp2_m1_k3')})
    for name, folder in src.items():
        rep['attacks'][name] = {}
        for att in ('jpeg50', 'blur2', 'resize50', 'noise0.05'):
            dst = OUT / 'att' / name / att; dst.mkdir(parents=True, exist_ok=True)
            for i in range(N_EVAL):
                with Image.open(folder / image_name(i)) as im:
                    attack(im.convert('RGB'), att, rng).save(dst / image_name(i))
            q = M.verifier_coordinates(dst, ev_rows, OUT / f'scores_att/{name}_{att}.npz') * sn
            rep['attacks'][name][att] = metrics(q, tau)
        print('ATT', name, json.dumps({a: {k: round(v[k], 3) for k in ('BA', 'bit24', 'tpr_tau', 'min_bit_mean')} for a, v in rep['attacks'][name].items()}), flush=True)
    write_json(OUT / 'pilot.json', rep)
    print('PILOT DONE', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
