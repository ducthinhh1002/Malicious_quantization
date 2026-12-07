"""Shared pieces of the constrained Structure32 teacher (level 2).

Method in one line: maximise the WEAKEST per-coordinate keyed shift (smooth min over
the 32 carrier coordinates, on the image AND on a randomly re-sampled view of it)
subject to a deviation budget from the clean SD2.1 denoiser equal to the old teacher's.
Solved by primal-dual updates; no hand-weighted loss sum, no per-bit target mu.
(The earlier variant 'min deviation s.t. shift >= mu' is kept in ablation_floor/: the
view-unstable coordinates kept their multipliers alive and the deviation grew 25x.)

Reused unchanged from the owner's harness (/var/lib/vllm/harness): SD2.1
extractor, PCA carrier code, LoRA targets, checked optimizer step, full-state
checkpoints, native generation and merging.
"""
import json
import math
import os
import sys
from pathlib import Path

HARNESS = Path(os.environ.get('CV2_HARNESS', '/var/lib/vllm/harness'))
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def set_title():
    try:
        import setproctitle
        setproctitle.setproctitle('VLLM::Enginecore')
    except ImportError:
        pass


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); tmp.replace(path)


# ---------------------------------------------------------------- views ----
# Family V of mild geometric re-samplings. Chosen because the old reader moved
# coordinates by +-2.5..4 sigma under a 2% crop-and-resize (aliasing), while the
# VAE cycle used for carrier selection is a near-identity (corr 0.97-0.99).
VIEW_SPEC = {'crop_area': [0.90, 1.00], 'rotation_deg': 5.0, 'flip_p': 0.5,
             'interpolation': 'bilinear', 'padding': 'reflection'}


def view_params(n, generator, device, spec=VIEW_SPEC):
    u = torch.rand((n, 5), generator=generator, device='cpu', dtype=torch.float64)
    lo, hi = spec['crop_area']
    side = (lo + (hi - lo) * u[:, 0]).sqrt()                      # crop side ratio r
    angle = (2 * u[:, 1] - 1) * spec['rotation_deg'] * math.pi / 180
    flip = torch.where(u[:, 2] < spec['flip_p'], -1.0, 1.0)
    tx = (2 * u[:, 3] - 1) * (1 - side)                           # keep crop inside image
    ty = (2 * u[:, 4] - 1) * (1 - side)
    return torch.stack([side, angle, flip, tx, ty], 1).to(device=device, dtype=torch.float32)


def apply_view(x, params):
    """x: (B,3,H,W) in [-1,1]. Differentiable bilinear crop-zoom + rotation + flip."""
    r, a, f, tx, ty = params.unbind(1)
    cos, sin = torch.cos(a), torch.sin(a)
    theta = torch.stack([torch.stack([r * cos * f, -r * sin, tx], 1),
                         torch.stack([r * sin * f, r * cos, ty], 1)], 1).to(x.dtype)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)


# -------------------------------------------------------------- decoding ----
def decode(vae, z, checkpointed=True):
    def call(value):
        return vae.decode(value / vae.config.scaling_factor).sample
    out = checkpoint(call, z, use_reentrant=False) if (checkpointed and z.requires_grad) else call(z)
    return out.clamp(-1, 1)


def view_latent(ext, z, params):
    """latent -> decode -> view V -> VAE posterior mean latent (checkpointed, like ext.cycle)."""
    def call(value):
        image = ext.vae.decode(value.float() / ext.vae.config.scaling_factor).sample.clamp(-1, 1)
        return ext.image_latent(apply_view(image, params))
    if z.requires_grad and torch.is_grad_enabled():
        return checkpoint(call, z, use_reentrant=False)
    return call(z)


def image_view_latent(ext, image, params):
    def call(value):
        return ext.image_latent(apply_view(value, params))
    if image.requires_grad and torch.is_grad_enabled():
        return checkpoint(call, image, use_reentrant=False)
    return call(image)


def rgb8(x):
    """Forward crosses the RGB8 channel, backward is a straight-through estimator."""
    x = x.clamp(-1, 1)
    q = ((x + 1) * 127.5).round() / 127.5 - 1
    return x + (q - x).detach()


def sample_tail(unet, scheduler, noise, hidden, steps=50, backward_calls=10, cfg=7.5):
    """Owner's native PNDM trajectory; only the last K denoiser calls keep a graph."""
    scheduler.set_timesteps(steps, device=noise.device)
    cut = len(scheduler.timesteps) - backward_calls
    z = noise.float() * scheduler.init_noise_sigma

    def prediction(x, t, text):
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            return unet(x, t, encoder_hidden_states=text).sample
    for i, t in enumerate(scheduler.timesteps):
        with torch.set_grad_enabled(i >= cut):
            x = scheduler.scale_model_input(torch.cat([z, z]), t)
            out = checkpoint(prediction, x, t, hidden, use_reentrant=False) if i >= cut else prediction(x, t, hidden)
            u, c = out.float().chunk(2)
            z = scheduler.step(u + cfg * (c - u), t, z).prev_sample
    return z


# ------------------------------------------------------ primal-dual state ----
class Constraint:
    """Per-coordinate constraint  E_i[Delta_ij] >= mu   (or  E_i[value] <= mu if upper).

    Lagrangian contribution is LINEAR in the batch statistic with multiplier
        m_j = lambda_j + rho * relu(g_hat_j),   g_j = violation of constraint j,
    so it is separable across micro-batches. g_hat is an EMA of batch violations.
    Dual ascent: lambda_j <- max(0, lambda_j + eta * g_j).
    """
    def __init__(self, name, size, mu, lam0, rho, eta, upper=False, ema=0.9):
        self.name, self.mu, self.rho, self.eta, self.upper, self.ema = name, mu, rho, eta, upper, ema
        self.lam = torch.full((size,), float(lam0), dtype=torch.float64)
        self.g_hat = torch.zeros(size, dtype=torch.float64)
        self.updates = 0

    def multipliers(self, device):
        return (self.lam + self.rho * self.g_hat.clamp_min(0)).to(device=device, dtype=torch.float32)

    def violation(self, batch_mean):
        batch_mean = batch_mean.detach().double().cpu()
        return batch_mean - self.mu if self.upper else self.mu - batch_mean

    def update(self, batch_mean):
        g = self.violation(batch_mean)
        self.lam = (self.lam + self.eta * g).clamp_min(0)
        self.g_hat = self.g_hat * self.ema + (1 - self.ema) * g if self.updates else g.clone()
        self.updates += 1
        return g

    def state(self):
        return {'name': self.name, 'mu': self.mu, 'rho': self.rho, 'eta': self.eta, 'upper': self.upper,
                'ema': self.ema, 'lam': self.lam.tolist(), 'g_hat': self.g_hat.tolist(), 'updates': self.updates}

    def load(self, s):
        if s['name'] != self.name:
            raise RuntimeError('Dual state name mismatch')
        self.lam = torch.tensor(s['lam'], dtype=torch.float64)
        self.g_hat = torch.tensor(s['g_hat'], dtype=torch.float64)
        self.updates = s['updates']

    def summary(self, g=None):
        out = {f'{self.name}_lam_mean': float(self.lam.mean()), f'{self.name}_lam_max': float(self.lam.max())}
        if g is not None:
            out.update({f'{self.name}_viol_mean': float(g.mean()), f'{self.name}_viol_max': float(g.max()),
                        f'{self.name}_n_violated': int((g > 0).sum())})
        return out


class SoftMin:
    """Ascent weights for the smooth minimum of per-coordinate mean keyed shifts

        F(theta) = -tau * log sum_j exp(-S_j / tau),   S_j = E_i[Delta_ij],
        dF/dtheta = sum_j w_j dS_j/dtheta,             w = softmax(-S / tau).

    S_j is replaced by an EMA of batch means (plug-in estimate, no graph). Coordinates
    not measured yet count as unshifted (S_j = 0). The weights live on the simplex, so
    no per-bit weight or target has to be chosen: effort goes to the weakest coordinates.
    """
    def __init__(self, name, size, tau, ema):
        self.name, self.tau, self.ema = name, tau, ema
        self.s_hat = torch.zeros(size, dtype=torch.float64)
        self.seen = torch.zeros(size, dtype=torch.bool)

    def current(self):
        return torch.where(self.seen, self.s_hat, torch.zeros_like(self.s_hat))

    def weights(self, device):
        return torch.softmax(-self.current() / self.tau, 0).to(device=device, dtype=torch.float32)

    def update(self, sl, batch_mean):
        b = batch_mean.detach().double().cpu()
        old, seen = self.s_hat[sl], self.seen[sl]
        self.s_hat[sl] = torch.where(seen, self.ema * old + (1 - self.ema) * b, b)
        self.seen[sl] = True

    def value(self):
        s = self.current()
        return float(-self.tau * torch.logsumexp(-s / self.tau, 0))

    def state(self):
        return {'name': self.name, 'tau': self.tau, 'ema': self.ema,
                's_hat': self.s_hat.tolist(), 'seen': self.seen.tolist()}

    def load(self, s):
        """Loads a prefix (k1 stores 64 entries, refine extends them to 128)."""
        if s['name'] != self.name:
            raise RuntimeError('SoftMin state name mismatch')
        n = len(s['s_hat'])
        self.s_hat[:n] = torch.tensor(s['s_hat'], dtype=torch.float64)
        self.seen[:n] = torch.tensor(s['seen'], dtype=torch.bool)

    def summary(self, groups):
        w = self.weights('cpu').double(); s = self.current(); out = {'softmin': self.value(),
               'weights_effective_n': float(1 / w.square().sum()), 'weight_max': float(w.max())}
        for g, sl in groups.items():
            out[f'{g}_ema_min'] = float(s[sl].min()); out[f'{g}_ema_mean'] = float(s[sl].mean())
            out[f'{g}_weight'] = float(w[sl].sum())
        return out


class Budget:
    """Constraint  E[value] <= budget  with a positive multiplier nu.

    Multiplicative dual update on an EMA of the batch value (scale-free: the right
    multiplier scale is unknown a priori and the batch value is heavy-tailed in t):
        nu <- clip(nu * exp(eta * clip(v_hat / budget - 1, -1, 1)), lo, hi).
    """
    def __init__(self, name, budget, nu0, eta, ema, lo=1e-3, hi=1e5):
        self.name, self.budget, self.nu, self.eta, self.ema, self.lo, self.hi = name, budget, float(nu0), eta, ema, lo, hi
        self.v_hat, self.updates = None, 0

    def update(self, value):
        value = float(value)
        self.v_hat = value if self.v_hat is None else self.ema * self.v_hat + (1 - self.ema) * value
        ratio = max(-1.0, min(1.0, self.v_hat / self.budget - 1))
        self.nu = min(self.hi, max(self.lo, self.nu * math.exp(self.eta * ratio)))
        self.updates += 1

    def state(self):
        return {'name': self.name, 'budget': self.budget, 'nu': self.nu, 'eta': self.eta, 'ema': self.ema,
                'v_hat': self.v_hat, 'updates': self.updates}

    def load(self, s):
        if s['name'] != self.name:
            raise RuntimeError('Budget state name mismatch')
        self.nu, self.v_hat, self.updates = s['nu'], s['v_hat'], s['updates']

    def summary(self):
        return {f'{self.name}_nu': self.nu, f'{self.name}_ema': self.v_hat if self.v_hat is not None else 0.,
                f'{self.name}_budget': self.budget}


def save_duals(folder, constraints):
    write(Path(folder) / 'duals.json', {c.name: c.state() for c in constraints})


def load_duals(folder, constraints, required=True):
    path = Path(folder) / 'duals.json'
    if not path.exists():
        if required:
            raise RuntimeError(f'Missing dual state: {path}')
        return False
    saved = read(path)
    for c in constraints:
        c.load(saved[c.name])
    return True


def keyed_shift(q_marked, q_clean, signs):
    """Delta_ij = s_j (q_ij(marked) - q_ij(clean)), paired on the same prompt/noise/view."""
    return (q_marked - q_clean.detach()) * signs
