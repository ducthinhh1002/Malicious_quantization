"""Pilot 7 (.21): keep the OLD frozen Structure32 carrier (ea4aefe8) and the Inject-1 cost; only fix the reversed bits.

Inject-1 step: dz = eta * unit(J^T w) with w = a * s  (uniform request; response G s -> bits 13/15/16/30 go negative).
Decorrelated Inject-1: w = (G_bar + rho * g I)^-1 (a * s)  -> predicted response ~ a * s for every bit; still exactly
1 reader forward + 1 backward, same eta, same ||dz|| as Inject-1. G_bar = mean exact Gram of validation 160..199 (old
carrier, latent path; gram_mean_sigma0.npy of the earlier pilot). References: secant 3 / 5 steps (margin 1) on the old carrier.
Eval: validation prompts 0..159 (disjoint from G_bar). Channels: none (PNG path) and Janus VQ at 384 px (vq384).
Writes only /var/lib/structure32_inference_broyden/oldfix.
"""
import collections, collections.abc, json, sys, time
from pathlib import Path
for _n in ['Mapping', 'MutableMapping', 'Sequence']:
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))
import numpy as np, torch
from PIL import Image
import method as M
import cm as C

B = Path('/var/lib/structure32_inference_broyden'); OUT = B / 'oldfix'; N, CH = 160, 16
JANUS = Path('/var/lib/structure32_janus_ar')
sys.path[:0] = [str(JANUS / 'deps'), str(JANUS / 'Janus')]


def decorrelated(model, z0, prompts, hidden, P, eta):
    s = model.signs; zg = z0.detach().float().requires_grad_(True)
    q = model.coordinates(zg, hidden); q0 = q.detach()
    a = (model.target - (q0 * s).mean(-1)).clamp_min(0)          # same request size as Inject-1
    w = (a[:, None] * s[None]) @ P
    g, = torch.autograd.grad((q * w).sum(), zg)
    move = (a > 0).float().view(-1, 1, 1, 1)
    return (zg + eta * move * g / g.flatten(1).norm(dim=1).clamp_min(1e-30).view(-1, 1, 1, 1)).detach()


def to_pil(model, z):
    return model.decode(z)          # native VAE decode + image_processor (uint8), as saved PNGs


def vq(janus, ims):
    small = [im.resize((384, 384), Image.Resampling.LANCZOS) for im in ims]
    x = torch.stack([torch.from_numpy(np.array(s, copy=True)).permute(2, 0, 1).float() / 127.5 - 1 for s in small])
    with torch.inference_mode():
        _, _, info = janus.gen_vision_model.encode(x.cuda().to(torch.bfloat16))
        dec = janus.gen_vision_model.decode_code(info[2].reshape(len(ims), 576).int(), shape=[len(ims), 8, 24, 24])
    arr = ((dec.float().cpu().clamp(-1, 1) + 1) * 127.5).numpy().transpose(0, 2, 3, 1).astype(np.uint8)
    return [Image.fromarray(a).resize((512, 512), Image.Resampling.LANCZOS) for a in arr]


def tensor(ims):
    return torch.stack([torch.from_numpy(np.array(i, copy=True)).permute(2, 0, 1).float() / 127.5 - 1 for i in ims]).cuda()


def metrics(Q, tau):
    ok = Q > 0; r = {'bit_acc': float(ok.mean()), 'accept24': float((ok.sum(1) >= 24).mean()), 'exact32': float(ok.all(1).mean()),
                     'neg_bits': int((Q.mean(0) < 0).sum()), 'min_bit_mean': float(Q.mean(0).min()),
                     'min_bit_acc': float(ok.mean(0).min()), 'TPR_tau': float((Q.mean(1) >= tau).mean())}
    rng = np.random.default_rng(0)
    for g in (4, 8, 16, 32):
        hits, acc = [], []
        for _ in range(1000 if g < 32 else 300):
            m = Q[rng.choice(len(Q), g, replace=False)].mean(0) > 0
            hits.append(m.all()); acc.append(m.sum() >= 24)
        r[f'FKR_g{g}'] = float(np.mean(hits)); r[f'agg{g}_accept24'] = float(np.mean(acc))
    return r


def main():
    t0 = time.monotonic(); OUT.mkdir(parents=True, exist_ok=True)
    import lpips
    from transformers import AutoModelForCausalLM
    import janus.models  # noqa: F401
    model = M.Injector(); M.use_reader(model); ext = model.ext; s = model.signs
    janus = AutoModelForCausalLM.from_pretrained(str(JANUS / 'model'), trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)
    Gb = torch.from_numpy(np.load(B / 'gram_mean_sigma0.npy')).cuda().float(); gm = Gb.diagonal().mean()
    I = torch.eye(32, device='cuda')
    P = {rho: torch.linalg.inv(Gb + rho * gm * I) for rho in (0.05, 0.3, 1.0)}
    pred = {rho: (s * (Gb @ (P[rho] @ s))).cpu().numpy() for rho in P}
    rep = {'note': 'pilot 7: old carrier, decorrelated Inject-1', 'N': N, 'tau': model.tau,
           'predicted_response_min': {str(k): float(v.min() / np.abs(v).mean()) for k, v in pred.items()},
           'inject1_predicted_neg_bits': np.where((s * (Gb @ s)).cpu().numpy() < 0)[0].tolist()}
    variants = {'inject1_eta4': lambda z0, pr, h: model.inject(z0, pr, 1, 4.0)[0][1],
                'inject1_eta6': lambda z0, pr, h: model.inject(z0, pr, 1, 6.0)[0][1]}
    for rho in P:
        for eta in (4.0, 6.0):
            variants[f'decor_rho{rho:g}_eta{eta:g}'] = (lambda rho, eta: lambda z0, pr, h: decorrelated(model, z0, pr, h, P[rho], eta))(rho, eta)
    coords = lambda z, h: model.coordinates(z, h)
    variants['secant3_m1'] = lambda z0, pr, h: C.amortized(coords, s, z0, h, Gb, 1.0, 3, True)[3]
    variants['secant5_m1'] = lambda z0, pr, h: C.amortized(coords, s, z0, h, Gb, 1.0, 5, True)[5]
    rows = M.rows_of('validation')[:N]; seeds = model.seeds(rows)
    acc = {v: {'none': [], 'vq384': [], 'lp': [], 'rel': [], 'sec': []} for v in list(variants) + ['clean']}
    for start in range(0, N, CH):
        pr = [r['text'] for r in rows[start:start + CH]]
        z0 = model.denoise(pr, seeds[start:start + CH]).float(); hidden = model.ext.text(pr)
        clean = to_pil(model, z0); xc = tensor(clean)
        for v in list(variants) + ['clean']:
            if v == 'clean':
                z = z0; acc[v]['sec'].append(0.0)
            else:
                torch.cuda.synchronize(); a = time.monotonic(); z = variants[v](z0, pr, hidden); torch.cuda.synchronize()
                acc[v]['sec'].append(time.monotonic() - a)
            ims = to_pil(model, z); x = tensor(ims)
            acc[v]['rel'].append(((z - z0).flatten(1).norm(dim=1) / z0.flatten(1).norm(dim=1)).cpu().numpy())
            with torch.no_grad():
                acc[v]['lp'].append(net(x, xc).flatten().cpu().numpy())
                acc[v]['none'].append((model.carrier.coordinates(ext.encode_image(x, pr)) * s).cpu().numpy())
                acc[v]['vq384'].append((model.carrier.coordinates(ext.encode_image(tensor(vq(janus, ims)), pr)) * s).cpu().numpy())
        print('chunk', start, round(time.monotonic() - t0, 1), flush=True)
    rep['variants'] = {}
    for v, d in acc.items():
        row = {'seconds_per_image': float(np.sum(d['sec']) / N), 'lpips': float(np.concatenate(d['lp']).mean()),
               'relnorm': float(np.concatenate(d['rel']).mean())}
        for ch in ('none', 'vq384'):
            row[ch] = metrics(np.concatenate(d[ch]), model.tau)
        rep['variants'][v] = row
        print('VAR', v, json.dumps({k: ({a: round(b, 3) for a, b in w.items() if a in ('bit_acc', 'accept24', 'exact32', 'neg_bits', 'TPR_tau', 'FKR_g8', 'FKR_g32', 'agg8_accept24', 'agg32_accept24')}
                                         if isinstance(w, dict) else round(w, 4)) for k, w in row.items()}), flush=True)
    (OUT / 'oldfix.json').write_text(json.dumps(rep, indent=2))
    print('OLDFIX DONE', round(time.monotonic() - t0, 1), json.dumps(rep['predicted_response_min']), rep['inject1_predicted_neg_bits'], flush=True)


if __name__ == '__main__':
    main()
