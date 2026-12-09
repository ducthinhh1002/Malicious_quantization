"""Why does the SD3.5 Structure32 teacher not transfer to Janus? (diagnostic, bit-based only)

A  SD3.5 teacher test images (v35 wm_test) and clean SD3.5 test images through Janus' input channel:
   orig (512), resize384 (LANCZOS 512->384->512), vq384 (384 -> Janus VQ encode/decode -> uint8 -> LANCZOS 512);
   scored with the SD3.5 verifier (reader35 + v35 carrier, unchanged).
B  Janus-Pro-1B unadapted images on the same structure32 test prompts (from the SD2.1 Janus runs), scored with the
   SD3.5 verifier and with the SD2.1 Structure32 verifier: per-bit accuracy -> which bits Janus is biased against.
Metrics: bit acc, per-image >=24/32 (theoretical 1% FPR: P(Bin(32,1/2) >= 24) = 0.35%), agg8/agg32 >=24/32, per-bit acc.
Writes only <B>/result.json.
"""
import collections, collections.abc, json, sys, time
from pathlib import Path
for _n in ['Mapping', 'MutableMapping', 'Sequence']:
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))
import numpy as np, torch
from PIL import Image

B = Path('/var/lib/structure32_inference_broyden/diag_sd35_janus')
SD35 = Path('/var/lib/sd35_trustmark/models/sd35m')
JANUS = Path('/var/lib/structure32_janus_ar')
SRC21 = Path('/var/lib/structure32_student12500/runs/structure32')
JBASE = Path('/var/lib/structure32_inference_broyden/students_old/runs/janus/base/images')
N = 1000
sys.path[:0] = [str(B), str(JANUS / 'deps'), str(JANUS / 'Janus')]


def name(i):
    return f'sample_{i:06d}.png'


def vq_roundtrip(janus, ims):
    small = [im.resize((384, 384), Image.Resampling.LANCZOS) for im in ims]
    x = torch.stack([torch.from_numpy(np.array(s, copy=True)).permute(2, 0, 1).float() / 127.5 - 1 for s in small])
    with torch.inference_mode():
        _, _, info = janus.gen_vision_model.encode(x.cuda().to(torch.bfloat16))
        dec = janus.gen_vision_model.decode_code(info[2].reshape(len(ims), 576).int(), shape=[len(ims), 8, 24, 24])
    arr = ((dec.float().cpu().clamp(-1, 1) + 1) * 127.5).numpy().transpose(0, 2, 3, 1).astype(np.uint8)
    return [Image.fromarray(a).resize((512, 512), Image.Resampling.LANCZOS) for a in arr]


def channel(ims, cond, janus):
    ims = [im if im.size == (512, 512) else im.resize((512, 512), Image.Resampling.LANCZOS) for im in ims]
    if cond == 'orig':
        return ims
    if cond == 'resize384':
        return [im.resize((384, 384), Image.Resampling.LANCZOS).resize((512, 512), Image.Resampling.LANCZOS) for im in ims]
    return vq_roundtrip(janus, ims)


def tensor(ims):
    return torch.stack([torch.from_numpy(np.array(i, copy=True)).permute(2, 0, 1).float() / 127.5 - 1 for i in ims]).cuda()


def metrics(Q):
    ok = Q > 0; r = {'bit_acc': float(ok.mean()), 'accept24': float((ok.sum(1) >= 24).mean()),
                     'exact32': float(ok.all(1).mean()), 'per_bit_acc': ok.mean(0).round(3).tolist()}
    for size in (8, 32):
        g = len(Q) // size; rng = np.random.default_rng(20261029 + size); acc, ba = [], []
        for _ in range(100):
            c = Q[rng.permutation(len(Q))[:g * size].reshape(g, size)].mean(1) > 0
            ba.append(c.mean()); acc.append((c.sum(1) >= 24).mean())
        r[f'agg{size}_bit_acc'] = float(np.mean(ba)); r[f'agg{size}_accept24'] = float(np.mean(acc))
    return r


def main():
    t0 = time.monotonic()
    from diffusers import AutoencoderKL, SD3Transformer2DModel, StableDiffusion3Pipeline
    from transformers import AutoModelForCausalLM
    import janus.models  # noqa: F401
    from reader35 import Reader35
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rows = json.loads((SRC21 / 'prompts.json').read_text())['test'][:N]
    net = SD3Transformer2DModel.from_pretrained(str(SD35), subfolder='transformer', torch_dtype=torch.float32, local_files_only=True).cuda()
    vae = AutoencoderKL.from_pretrained(str(SD35), subfolder='vae', torch_dtype=torch.float32, local_files_only=True).cuda()
    pipe = StableDiffusion3Pipeline.from_pretrained(str(SD35), transformer=net, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True); reader = Reader35(pipe, vae, net)
    key = json.loads((B / 'carrier/key.json').read_text()); sel = key['selected_pc_indices']
    pca = torch.load(B / 'carrier/pca.pt', map_location='cpu', weights_only=True)
    mean, basis = pca['mean'].float().cuda(), pca['basis'][:, sel].float().cuda()
    sig = torch.tensor(key['sigmas']).float().cuda(); signs = np.asarray(key['signs'], dtype=np.float64)
    janus = AutoModelForCausalLM.from_pretrained(str(JANUS / 'model'), trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    sets = {'sd35_teacher_wm': B / 'v35_wm_test', 'sd35_clean': B / 'clean_test', 'janus_base': JBASE}
    res = {}
    for set_name, folder in sets.items():
        for cond in (('orig', 'resize384', 'vq384') if set_name != 'janus_base' else ('orig',)):
            q = []
            for start in range(0, N, 8):
                ids = list(range(start, min(start + 8, N))); ims = []
                for i in ids:
                    with Image.open(folder / name(i)) as im:
                        ims.append(im.convert('RGB'))
                ims = channel(ims, cond, janus)
                with torch.no_grad():
                    f = reader.encode_image(tensor(ims), [rows[i]['text'] for i in ids])
                    q.append((((f.float() - mean) @ basis) / (sig + 1e-8)).cpu().numpy())
            Q = np.concatenate(q).astype(np.float64)
            Q = np.where(Q >= 0, 1.0, -1.0) * signs * np.maximum(np.abs(Q), 1e-12)     # >=0 counts as +1 (score35 rule)
            res[f'{set_name}/{cond}'] = metrics(Q)
            m = res[f'{set_name}/{cond}']
            print('DIAG', f'{set_name}/{cond}', json.dumps({k: round(v, 3) for k, v in m.items() if k != 'per_bit_acc'}), flush=True)
            (B / 'result.json').write_text(json.dumps(res, indent=2))
    print('DIAG DONE', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
