"""Exploratory pilot 3: Inject-1 cost budget (<= 1 reader forward + 1 reader backward per image at inference).

A  GN-1        one amortized Gauss-Newton step with the per-bit margin target, self-normalized per image:
               r = s*(m - s*q)+,  w = P r  (P = (G_bar + lam*g I)^-1, G_bar from validation images 160..199),
               g = J^T w (one backward),  alpha = w.r / ||g||^2  (exact, since w^T J g = ||g||^2),  dz = gamma*alpha*g
B  universal   one latent pattern U (4x64x64) for the key, learned OFFLINE once on clean latents of TRAIN prompts with the
               EOT hinge loss of eot.py (decode -> {none, jpeg50 ST, blur2, resize50, noise0.05} -> encode -> reader).
               Inference: z = z0 + U  (no reader pass at all).
C  U + GN-1    z = z0 + U, then one GN-1 step (1 forward + 1 backward).
Evaluated on validation prompts 0..95 (disjoint from U's train prompts) with the PNG verifier, 7 attacks.
Writes only under pilot/."""
import json, time
import numpy as np, torch
from PIL import Image
import method as M
import pilot as P
import eot as E
from common import image_name, write_json

OUT = P.OUT; VAL = M.RUN / 'validation'; N, CH = 96, 16
N_TRAIN, ITERS, SNAP, BATCH, SUB, LR_U, MARGIN_U = 256, 300, (50, 100, 200, 300), 8, 4, 0.005, 1.0
GN_GRID = ((1.0, 1.0), (1.5, 1.0), (1.0, 1.5), (1.5, 1.5))      # (margin, gamma)
ATTACKS = ('jpeg50', 'blur2', 'resize50', 'noise0.05', 'jpeg30', 'bright1.3', 'crop90')


def gn1(model, z, hidden, Pm, m, gamma):
    s = model.signs
    zg = z.detach().clone().float().requires_grad_(True)
    q = model.coordinates(zg, hidden)
    r = s * (m - s * q.detach()).clamp_min(0)
    w = r @ Pm
    g, = torch.autograd.grad((q * w).sum(), zg)
    with torch.no_grad():
        alpha = (w * r).sum(-1) / g.flatten(1).square().sum(-1).clamp_min(1e-30)
        return (z.detach().float() + gamma * alpha.view(-1, 1, 1, 1) * g).detach()


def learn_universal(model, log):
    ext, s = model.ext, model.signs; sf = ext.vae.config.scaling_factor
    rows = M.rows_of('train')[:N_TRAIN]; seeds = model.seeds(rows); Z = []
    for start in range(0, N_TRAIN, CH):
        Z.append(model.denoise([r['text'] for r in rows[start:start + CH]], seeds[start:start + CH]).float())
    Z = torch.cat(Z); texts = [r['text'] for r in rows]
    U = torch.nn.Parameter(torch.zeros_like(Z[:1])); opt = torch.optim.Adam([U], lr=LR_U)
    gen = torch.Generator().manual_seed(0); snaps, t0 = {}, time.monotonic()
    for it in range(1, ITERS + 1):
        idx = torch.randperm(N_TRAIN, generator=gen)[:BATCH].tolist(); per = []
        opt.zero_grad(set_to_none=True); U.grad = torch.zeros_like(U)
        for k in range(0, BATCH, SUB):
            ids = idx[k:k + SUB]; hidden = ext.text([texts[i] for i in ids])
            z = Z[ids] + U
            x = ext.vae.decode(z / sf).sample.clamp(-1, 1)
            xl = x.detach().requires_grad_(True); gx = torch.zeros_like(xl)
            for name in E.CHANNELS:
                q = model.carrier.coordinates(ext._latent_features(ext.image_latent(E.channel(xl, name)), hidden))
                loss = (MARGIN_U - s * q).clamp_min(0).square().mean(-1)
                g, = torch.autograd.grad(loss.sum() / BATCH, xl); gx += g; per.append(loss.detach().mean())
            gu, = torch.autograd.grad(x, U, gx); U.grad += gu
        opt.step()
        if it % 10 == 0 or it in SNAP:
            rel = float(U.detach().norm() / Z.flatten(1).norm(dim=1).mean())
            log.append({'it': it, 'loss': float(torch.stack(per).mean()), 'relnorm': rel, 'sec': round(time.monotonic() - t0, 1)})
            print('U', json.dumps(log[-1]), flush=True)
        if it in SNAP:
            snaps[it] = U.detach().clone(); torch.save(snaps[it].cpu(), OUT / f'universal_U_it{it}.pt')
    return snaps


def main():
    t0 = time.monotonic(); OUT.mkdir(parents=True, exist_ok=True)
    model = M.Injector(); M.use_reader(model)
    s = model.signs; sn = s.cpu().numpy().astype(np.float64); tau = model.tau
    Gb = torch.from_numpy(np.load(OUT / 'gram_mean_sigma0.npy')).cuda().float()
    Pm = torch.linalg.inv(Gb + P.LAM * Gb.diagonal().mean() * P.I32)
    rep = {'note': 'exploratory pilot 3, Inject-1 budget; U learned on train prompts 0..255, eval on validation 0..95',
           'N_TRAIN': N_TRAIN, 'ITERS': ITERS, 'LR_U': LR_U, 'MARGIN_U': MARGIN_U, 'channels': E.CHANNELS, 'u_log': []}
    snaps = learn_universal(model, rep['u_log'])
    rep['u_seconds'] = round(time.monotonic() - t0, 1)
    rows = M.rows_of('validation')[:N]; seeds = model.seeds(rows)
    rel, timing = {}, {}
    def keep(name, z, z0, start):
        rel.setdefault(name, []).append(((z - z0.float()).flatten(1).norm(dim=1) / z0.float().flatten(1).norm(dim=1)).cpu().numpy())
        M.save_pngs(model.decode(z), OUT / 'img' / name, start)
    def timed(name, fn):
        torch.cuda.synchronize(); a = time.monotonic(); z = fn(); torch.cuda.synchronize()
        timing.setdefault(name, []).append(time.monotonic() - a); return z
    for start in range(0, N, CH):
        pr = [r['text'] for r in rows[start:start + CH]]
        a = time.monotonic(); z0 = model.denoise(pr, seeds[start:start + CH]); torch.cuda.synchronize()
        timing.setdefault('denoise50', []).append(time.monotonic() - a)
        hidden = model.ext.text(pr)
        keep('i1p_inject1_eta4_recomputed', timed('inject1', lambda: model.inject(z0, pr, 1, 4.0)[0][1]), z0, start)
        for m, gm in GN_GRID:
            keep(f'i1p_gn1_m{m:g}_g{gm:g}', timed(f'gn1_m{m:g}_g{gm:g}', lambda: gn1(model, z0, hidden, Pm, m, gm)), z0, start)
        for it, U in snaps.items():
            zu = timed(f'U{it}', lambda: z0.float() + U); keep(f'i1p_U{it}', zu, z0, start)
            keep(f'i1p_U{it}_gn1', timed(f'U{it}_gn1', lambda: gn1(model, zu, hidden, Pm, 1.0, 1.0)), z0, start)
        print('chunk', start, round(time.monotonic() - t0, 1), flush=True)
    rep['seconds_per_image'] = {k: float(np.sum(v) / N) for k, v in timing.items()}
    rng = np.random.default_rng(0); rep['variants'] = {}
    src = {'clean': VAL / 'clean', 'inject1_eta4_saved': VAL / 'eta4/inject1',
           'hinge_gnex_m1_k3': OUT / 'img/hinge_gnex_m1_k3', 'eot_m1_s40': OUT / 'img/eot_m1_s40'}
    src.update({n: OUT / 'img' / n for n in rel})
    for name, folder in src.items():
        n = 64 if name.startswith('eot') else N
        rr = rows[:n]; row = {}
        if name != 'clean':
            lp, ps = M.quality(folder, VAL / 'clean', n, OUT / f'quality/{name}.npz')
            row.update(lpips=float(lp.mean()), psnr=float(ps.mean()), lpips_p95=float(np.percentile(lp, 95)))
        if name in rel:
            row['relnorm'] = float(np.concatenate(rel[name]).mean())
        row['none'] = P.metrics(M.verifier_coordinates(folder, rr, OUT / f'scores_i1p/{name}_none.npz') * sn, tau)
        for att in ATTACKS:
            dst = OUT / 'att_i1p' / name / att; dst.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                with Image.open(folder / image_name(i)) as im:
                    E.attack(im.convert('RGB'), att, rng).save(dst / image_name(i))
            row[att] = P.metrics(M.verifier_coordinates(dst, rr, OUT / f'scores_i1p/{name}_{att}.npz') * sn, tau)
        rep['variants'][name] = row
        print('I1P', name, json.dumps({a: ({k: round(v[k], 3) for k in ('BA', 'bit24', 'bit32')} if isinstance(v, dict) else round(v, 4))
                                       for a, v in row.items()}), flush=True)
        write_json(OUT / 'inject1plus.json', rep)
    print('TIMING', json.dumps(rep['seconds_per_image']), flush=True)
    print('I1P DONE', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
