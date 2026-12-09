"""Diagnostic (.21): does the teacher watermark survive the Janus input channel before any student learning?

Conditions on 1000 test images:
    orig       the 512 px PNG
    resize384  PIL LANCZOS 512 -> 384 -> uint8 -> LANCZOS 512         (resolution change only)
    vq384      LANCZOS 384 -> Janus-Pro-1B VQ encode (gen_vision_model, BF16, as the student tokenizer) -> decode_code
               -> uint8 (save_rgb rule) -> LANCZOS 512                   (exactly what the AR student is trained on)
Image sets / readers:
    cm_wm, cm_clean     channel-matched carrier (beta 3) teacher test vs clean SD2.1 test; SD2.1 Structure32 reader
    old_wm, old_clean   structure32 refine600 teacher test vs clean SD2.1 test; same reader, old carrier (ea4aefe8)
    tm_wm, tm_clean     TrustMark SD3.5 teacher test vs clean SD3.5 test; author TrustMark-Q decoder (100 bits)
Writes only /var/lib/structure32_inference_broyden/vq_roundtrip/result.json.
"""
import collections, collections.abc, json, sys, time
from pathlib import Path
for _n in ['Mapping', 'MutableMapping', 'Sequence']:
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))
import numpy as np, torch
from PIL import Image

B = Path('/var/lib/structure32_inference_broyden'); OUT = B / 'vq_roundtrip'; N = 1000
JANUS = Path('/var/lib/structure32_janus_ar')
SOURCE = Path('/var/lib/structure32_student12500/runs/structure32')
TM = Path('/var/lib/sd35_trustmark')
TM_CODE = Path('/var/lib/baseline_mentor35/benchmark/methods/trustmark/official/python')
SETS = {'cm_wm': B / 'teacher_cm_b3_s5_m25/teacher_wm_test', 'cm_clean': B / 'teacher_cm_b3_s5_m25/clean_test',
        'old_wm': SOURCE / 'images/teacher_wm_test', 'old_clean': SOURCE / 'images/teacher_clean_test',
        'tm_wm': TM / 'images/teacher_wm_test', 'tm_clean': TM / 'images/clean_test'}
CONDS = ('orig', 'resize384', 'vq384')
sys.path[:0] = [str(JANUS / 'deps'), str(JANUS / 'Janus')]


def name(i):
    return f'sample_{i:06d}.png'


def load_janus():
    from transformers import AutoModelForCausalLM
    import janus.models  # noqa: F401  (registers the multi_modality model)
    m = AutoModelForCausalLM.from_pretrained(str(JANUS / 'model'), trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    return m.requires_grad_(False)


def channel(ims, cond, janus):
    """list of PIL 512 -> list of PIL 512 after the condition."""
    if cond == 'orig':
        return ims
    small = [im.resize((384, 384), Image.Resampling.LANCZOS) for im in ims]
    if cond == 'resize384':
        return [s.resize((512, 512), Image.Resampling.LANCZOS) for s in small]
    x = torch.stack([torch.from_numpy(np.array(s, copy=True)).permute(2, 0, 1).float() / 127.5 - 1 for s in small])
    with torch.inference_mode():
        _, _, info = janus.gen_vision_model.encode(x.cuda().to(torch.bfloat16))
        codes = info[2].reshape(len(ims), 576)
        dec = janus.gen_vision_model.decode_code(codes.int(), shape=[len(ims), 8, 24, 24])
    arr = ((dec.float().cpu().clamp(-1, 1) + 1) * 127.5).numpy().transpose(0, 2, 3, 1).astype(np.uint8)   # save_rgb rule
    return [Image.fromarray(a).resize((512, 512), Image.Resampling.LANCZOS) for a in arr]


def bits_metrics(Q, nbits, thr=None, score=None):
    ok = Q > 0; r = {'bit_acc': float(ok.mean()), 'min_bit_acc': float(ok.mean(0).min())}
    if nbits == 32:
        r.update(accept24=float((ok.sum(1) >= 24).mean()), exact32=float(ok.all(1).mean()))
    else:
        r.update(exact100=float(ok.all(1).mean()), mean_matches=float(ok.sum(1).mean()))
    if thr is not None:
        r['detect'] = float((score >= thr).mean()) if nbits == 32 else float((ok.sum(1) > thr).mean())
    for size in (8, 32):
        g = len(Q) // size; rng = np.random.default_rng(20261029 + size); ba, acc = [], []
        for _ in range(100):
            ids = rng.permutation(len(Q))[:g * size].reshape(g, size); c = Q[ids].mean(1) > 0
            ba.append(c.mean()); acc.append(((c.sum(1) >= 24) if nbits == 32 else c.all(1)).mean())
        r[f'agg{size}_bit_acc'] = float(np.mean(ba)); r[f'agg{size}_{"accept24" if nbits == 32 else "exact100"}'] = float(np.mean(acc))
    return r


def main():
    t0 = time.monotonic(); OUT.mkdir(parents=True, exist_ok=True)
    from semantic_teacher import extractor, numerical_policy, pixels
    from semantic_carrier import SemanticCarrier
    numerical_policy()
    rows = json.loads((SOURCE / 'prompts.json').read_text())['test'][:N]
    ext = extractor(SOURCE); old = SemanticCarrier.load(SOURCE / 'carrier', 'cuda')
    gen = json.loads((B / 'teacher_cm_b3_s5_m25/generation.json').read_text())
    cmc = torch.load(B / 'cm2/carriers.pt', weights_only=False)[gen['carrier_key']]
    mu, W = cmc['mu'].cuda().float(), cmc['W'].cuda().float()
    key_cm = np.asarray(gen['key'], dtype=np.float64); key_old = old.signs.cpu().numpy().astype(np.float64)
    tau_cm = json.loads((B / 'students_cm/data/assets/threshold_cm.json').read_text())['threshold']
    tau_old = json.loads((SOURCE / 'teacher_fp/calibration_target.json').read_text())['threshold']
    sys.path.insert(0, str(TM_CODE))
    from trustmark import TrustMark
    from torchvision.transforms.functional import to_tensor
    tm = TrustMark(use_ECC=False, verbose=False, model_type='Q', loadRemover=False, device='cuda')
    key_tm = np.asarray(json.loads((TM / 'trustmark_key.json').read_text())['key'], dtype=np.float64) * 2 - 1
    thr_tm = json.loads((TM / 'threshold.json').read_text())['threshold_matches']
    janus = load_janus(); res = {}
    for set_name, folder in SETS.items():
        for cond in CONDS:
            q_cm, q_old, q_tm = [], [], []
            for start in range(0, N, 8):
                ids = list(range(start, min(start + 8, N)))
                ims = []
                for i in ids:
                    with Image.open(folder / name(i)) as im:
                        ims.append(im.convert('RGB'))
                ims = channel(ims, cond, janus)
                if set_name.startswith('tm'):
                    xb = torch.stack([to_tensor(tm.get_the_image_for_processing(im).resize((245, 245), Image.Resampling.BILINEAR)) * 2 - 1 for im in ims])
                    with torch.inference_mode():
                        q_tm.append(tm.decoder.decoder(xb.cuda()).float().cpu().numpy())
                else:
                    x = torch.stack([torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 127.5 - 1 for im in ims]).cuda()
                    with torch.no_grad():
                        f = ext.encode_image(x, [rows[i]['text'] for i in ids]).float()
                        q_cm.append(((f - mu) @ W).cpu().numpy()); q_old.append(old.coordinates(f).cpu().numpy())
            if set_name.startswith('tm'):
                Q = np.concatenate(q_tm) * key_tm
                res[f'{set_name}/{cond}/trustmark'] = bits_metrics(Q, 100, thr_tm)
            else:
                Qc, Qo = np.concatenate(q_cm) * key_cm, np.concatenate(q_old) * key_old
                res[f'{set_name}/{cond}/cm'] = bits_metrics(Qc, 32, tau_cm, Qc.mean(1))
                res[f'{set_name}/{cond}/old'] = bits_metrics(Qo, 32, tau_old, Qo.mean(1))
            for k in [k for k in res if k.startswith(f'{set_name}/{cond}/')]:
                print('VQ', k, json.dumps({a: round(b, 3) for a, b in res[k].items()}), flush=True)
            (OUT / 'result.json').write_text(json.dumps(res, indent=2))
    print('VQ DONE', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
