"""The 18 evaluation conditions; copied verbatim from the previous evaluation so numbers stay comparable."""
import torch

ATTACKS = ['none', 'crop0.98', 'crop0.95', 'crop0.9', 'crop0.75', 'rot1', 'rot3', 'rot5', 'rot15', 'rot45', 'flip',
           'drop0.96', 'drop0.9', 'gauss0.025', 'gauss0.05', 'blur15', 'bright0.7', 'resize384']


def attack(x, name, index):
    """x: (3,H,W) float in [0,1] on CPU. Same params for the same image index in every set."""
    from torchvision.transforms import functional as F, InterpolationMode as I
    if name == 'none':
        return x
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261030 + index)
        h, w = x.shape[-2:]
        if name.startswith('crop'):
            a = float(name[4:]); ch, cw = round(h * a ** .5), round(w * a ** .5)
            top = int(torch.randint(h - ch + 1, ())); left = int(torch.randint(w - cw + 1, ()))
            y = F.resized_crop(x, top, left, ch, cw, [h, w], I.BILINEAR, antialias=True)
        elif name.startswith('rot'):
            d = float(name[3:]); ang = float(torch.empty(()).uniform_(-d, d))
            y = F.rotate(x, ang, interpolation=I.NEAREST, fill=.5)
        elif name == 'flip':
            y = F.hflip(x)
        elif name.startswith('drop'):
            keep = torch.rand((1, h, w)) < float(name[4:]); y = torch.where(keep, x, torch.full_like(x, .5))
        elif name.startswith('gauss'):
            y = (x + torch.randn_like(x) * float(name[5:])).clamp(0, 1)
        elif name == 'blur15':
            y = F.gaussian_blur(x, [15, 15], float(torch.empty(()).uniform_(.1, 2.)))
        elif name.startswith('bright'):
            y = F.adjust_brightness(x, float(name[6:]))
        elif name == 'resize384':
            y = F.resize(F.resize(x, [384, 384], I.BICUBIC, antialias=True), [h, w], I.BICUBIC, antialias=True)
        else:
            raise ValueError(name)
    return (y.clamp(0, 1) * 255).round() / 255
