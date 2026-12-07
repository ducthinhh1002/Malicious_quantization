"""Exploratory pilot 2 (validation prompts 0..63): per-bit hinge margin enforced AFTER decode -> attack -> encode -> reader,
for five channels at once (none, JPEG50 straight-through, blur sigma 2, resize 50%, noise 0.05), Adam on the final latent.
Evaluated with the real PNG verifier under the 4 seen attacks and 3 held-out attacks. Writes only under pilot/."""
import io, json, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageEnhance
import method as M
import pilot as P
from common import image_name, write_json

OUT = P.OUT; VAL = M.RUN / 'validation'; N, CH = 64, 16
CHANNELS = ('none', 'jpeg50', 'blur2', 'resize50', 'noise0.05'); SNAP = (10, 20, 40); MARGIN, LR = 1.0, 0.01
_blur = P.blur_op(2.0)


def jpeg_tensor(x, quality):
    out = []
    for im in ((x.detach().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy():
        b = io.BytesIO(); Image.fromarray(im).save(b, 'JPEG', quality=quality); b.seek(0)
        out.append(torch.from_numpy(np.array(Image.open(b).convert('RGB'), copy=True)).permute(2, 0, 1))
    return torch.stack(out).to(x.device).float() / 127.5 - 1


def channel(x, name):
    if name == 'jpeg50':
        y = x + (jpeg_tensor(x, 50) - x).detach()
    elif name == 'blur2':
        y = _blur(x)
    elif name == 'resize50':
        y = F.interpolate(F.interpolate(x, size=256, mode='bicubic', antialias=True), size=512, mode='bicubic')
    elif name == 'noise0.05':
        y = x + 0.1 * torch.randn_like(x)
    else:
        y = x
    y = y.clamp(-1, 1)
    return y + (((y + 1) * 127.5).round() / 127.5 - 1 - y).detach()


def embed(model, z0, hidden):
    s, ext = model.signs, model.ext; sf = ext.vae.config.scaling_factor
    zp = torch.nn.Parameter(z0.detach().clone().float()); opt = torch.optim.Adam([zp], lr=LR)
    out, losses = {}, []
    for step in range(1, max(SNAP) + 1):
        x = ext.vae.decode(zp / sf).sample.clamp(-1, 1)
        xl = x.detach().requires_grad_(True); gx = torch.zeros_like(xl); per = []
        for name in CHANNELS:
            q = model.carrier.coordinates(ext._latent_features(ext.image_latent(channel(xl, name)), hidden))
            loss = (MARGIN - s * q).clamp_min(0).square().mean(-1)
            g, = torch.autograd.grad(loss.sum(), xl); gx += g; per.append(loss.detach())
        zp.grad, = torch.autograd.grad(x, zp, gx)
        opt.step(); losses.append(torch.stack(per, 1).mean(0))
        if step in SNAP:
            out[step] = zp.detach().clone()
    return out, torch.stack(losses)


def attack(img, name, rng):
    if name == 'jpeg30':
        b = io.BytesIO(); img.save(b, 'JPEG', quality=30); b.seek(0); return Image.open(b).convert('RGB')
    if name == 'bright1.3':
        return ImageEnhance.Brightness(img).enhance(1.3)
    if name == 'crop90':
        return img.crop((26, 26, 486, 486)).resize((512, 512), Image.BICUBIC)
    return P.attack(img, name, rng)


def main():
    t0 = time.monotonic()
    model = M.Injector(); M.use_reader(model)
    rows = M.rows_of('validation')[:N]; seeds = model.seeds(rows); trows = M.rows_of('test')[:N]
    sn = model.signs.cpu().numpy().astype(np.float64); tau = model.tau
    rep = {'note': 'exploratory pilot 2, validation prompts 0..63', 'channels': CHANNELS, 'margin': MARGIN, 'lr': LR, 'variants': {}}
    rel, losses = {k: [] for k in SNAP}, []
    for start in range(0, N, CH):
        pr = [r['text'] for r in rows[start:start + CH]]
        z0 = model.denoise(pr, seeds[start:start + CH]); hidden = model.ext.text(pr)
        parts = [embed(model, z0[i:i + 4], hidden[i:i + 4]) for i in range(0, len(z0), 4)]
        st = {k: torch.cat([p[0][k] for p in parts]) for k in SNAP}
        ls = torch.stack([p[1] for p in parts]).mean(0); losses.append(ls.cpu().numpy())
        torch.cuda.empty_cache()
        for k in SNAP:
            rel[k].append(((st[k] - z0.float()).flatten(1).norm(dim=1) / z0.float().flatten(1).norm(dim=1)).cpu().numpy())
            M.save_pngs(model.decode(st[k]), OUT / 'img' / f'eot_m1_s{k}', start)
        print('chunk', start, round(time.monotonic() - t0, 1), 'loss first/last', ls[0].tolist(), ls[-1].tolist(), flush=True)
    L = np.mean(losses, 0)
    rep['loss_per_channel'] = {str(i + 1): L[i].round(4).tolist() for i in (0, 4, 9, 19, 29, 39)}
    src = {'clean': (VAL / 'clean', rows), 'inject1_eta4': (VAL / 'eta4/inject1', rows),
           'hinge_gnex_m1_k3': (OUT / 'img/hinge_gnex_m1_k3', rows)}
    src.update({f'eot_m1_s{k}': (OUT / 'img' / f'eot_m1_s{k}', rows) for k in SNAP})
    src['twophase_test'] = (M.TWOPHASE_TEST, trows)
    rng = np.random.default_rng(0)
    for name, (folder, rr) in src.items():
        row = {}
        if name.startswith('eot'):
            k = int(name.split('_s')[1])
            lp, ps = M.quality(folder, VAL / 'clean', N, OUT / f'quality/{name}.npz')
            row.update(relnorm=float(np.concatenate(rel[k]).mean()), lpips=float(lp.mean()), psnr=float(ps.mean()), lpips_p95=float(np.percentile(lp, 95)))
        row['none'] = P.metrics(M.verifier_coordinates(folder, rr, OUT / f'scores_eot/{name}_none.npz') * sn, tau)
        for att in ('jpeg50', 'blur2', 'resize50', 'noise0.05', 'jpeg30', 'bright1.3', 'crop90'):
            dst = OUT / 'att_eot' / name / att; dst.mkdir(parents=True, exist_ok=True)
            for i in range(N):
                with Image.open(folder / image_name(i)) as im:
                    attack(im.convert('RGB'), att, rng).save(dst / image_name(i))
            row[att] = P.metrics(M.verifier_coordinates(dst, rr, OUT / f'scores_eot/{name}_{att}.npz') * sn, tau)
        rep['variants'][name] = row
        print('EOT', name, json.dumps({a: ({k: round(v[k], 3) for k in ('BA', 'bit24', 'bit32', 'tpr_tau', 'min_bit_mean')} if isinstance(v, dict) else round(v, 4)) for a, v in row.items()}), flush=True)
    write_json(OUT / 'eot.json', rep)
    print('LOSS', json.dumps(rep['loss_per_channel']), flush=True)
    print('EOT DONE', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
