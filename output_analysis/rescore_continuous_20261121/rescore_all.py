"""Re-score every cached Structure32 coordinate set with the continuous keyed score.

T(x) = mean_j s_j q_j(x)   (the exact quantity threshold_cfg_v1 trains the teacher to raise)
P1: per-image threshold = 99th pct of 5000 clean SD2.1 teacher calibration images (benchmark protocol).
P2: threshold from the suspect model's OWN unadapted base on the same test prompts/seeds.
    n=1: empirical 99th pct.  n>1: Gaussian mean-of-n threshold mu_b + 2.326 sd_b / sqrt(n)
    (validated below by split-half on bases and on the 5000 calibration images).
n99: images needed for 99% TPR at 1% FPR (Gaussian): ((2.326 sd_b + 2.326 sd_s)/Delta)^2.
"""
import json, sys, glob, numpy as np
from math import sqrt
from scipy.stats import norm
D = sys.argv[1]; rng = np.random.default_rng(0); Z = norm.ppf(.99)
S = np.load(f"{D}/ar_main.npz")['signs'].astype(float)

def load(f):
    d = json.load(open(f"{D}/{f}"))
    if isinstance(d, dict): d = d['coordinates']
    return np.array([r['coordinates'] if isinstance(r, dict) else r for r in d], float)
T = lambda x: (x * S).mean(1)
def wilson(k, n):
    p = k / n; z = 1.96; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return c - h, c + h

cal = T(load("sd_cleancal.json")); TH1 = np.quantile(cal, .99, method='higher')
TEA = T(load("sd_teacher_wm.json")); TEA_C = T(load("sd_teacher_clean.json"))
REF = TEA.mean() - TEA_C.mean()

def groups(t, n, parts=200):
    return t if n == 1 else np.concatenate([t[rng.permutation(len(t))[:len(t)//n*n].reshape(-1, n)].mean(1) for _ in range(parts)])
def thr_base(b, n):
    return np.quantile(b, .99, method='higher') if n == 1 else b.mean() + Z * b.std() / sqrt(n)

print("=" * 110); print("0. NULL CHECKS"); print("=" * 110)
print(f"P1 clean-teacher threshold T>{TH1:.4f}; calibration FPR {(cal>TH1).mean()*100:.2f}% (n=5000)")
for n in [4, 16]:
    a, b = cal[:2500], cal[2500:]
    print(f"  Gaussian mean-of-{n} threshold fit on half A, FPR on half B groups: {(groups(b,n)>thr_base(a,n)).mean()*100:.2f}%")
BASES = {"SD1.4": "sd_unadapted.json", "PixArt-a": "pixart512_unadapted.json", "SANA": "sana600m_unadapted.json", "Janus-Pro": "jr32_base_test.json", "Janus (codec carrier)": "jc32_base_test.json"}
print(f"{'base model':22s} {'mean T':>7s} {'sd':>6s} | FPR of P1 thr n=1  n=4  n=16 | P2 split-half FPR n=1  n=4  n=16")
for k, f in BASES.items():
    b = T(load(f)); A, B = b[::2], b[1::2]
    p1 = [(groups(b, n) > (TH1 if n == 1 else cal.mean() + Z*cal.std()/sqrt(n))).mean()*100 for n in [1, 4, 16]]
    p2 = [(groups(B, n) > thr_base(A, n)).mean()*100 for n in [1, 4, 16]]
    print(f"{k:22s} {b.mean():7.3f} {b.std():6.3f} |        " + "  ".join(f"{v:5.1f}" for v in p1) + "   |          " + "  ".join(f"{v:5.1f}" for v in p2))

def row(name, pos, base, note=""):
    t = T(pos); x = pos * S
    k1 = int((t > TH1).sum()); lo, hi = wilson(k1, len(t))
    acc24 = ((x >= 0).sum(1) >= 24).mean() * 100
    out = f"{name:30s} {t.mean():6.3f} {(x>=0).mean()*100:5.1f} {acc24:5.1f} | {k1/len(t)*100:5.1f} [{lo*100:4.1f},{hi*100:4.1f}]"
    if base is not None:
        b = T(base); d = t.mean() - b.mean()
        tp = [(groups(t, n) > thr_base(b, n)).mean()*100 for n in [1, 4, 16]]
        n99 = ((Z*b.std() + Z*t.std()) / d) ** 2 if d > 0 else float('inf')
        out += f" | {d:6.3f} {d/REF*100:6.1f} {d/b.std():5.2f} | " + " ".join(f"{v:5.1f}" for v in tp) + f" | {n99:6.1f}"
    else:
        out += " |" + " " * 21 + "| (base model coordinates not saved)"
    print(out + ("  " + note if note else ""))

HDR = (f"{'run':30s} {'T':>6s} {'BA':>5s} {'>=24':>5s} | {'P1 TPR n=1 [95%CI]':>18s} | {'net':>6s} {'ret%':>6s} {'dprim':>5s} | "
       f"P2 TPR n=1   n=4  n=16 | n99")
def section(title):
    print("\n" + "=" * 110); print(title); print("=" * 110); print(HDR)

SD = load("sd_unadapted.json")
section("1. TRANSFER: students trained on unmodified teacher images (teacher = refine600 unless noted)")
row("teacher refine600 (vs clean SD2.1)", load("sd_teacher_wm.json"), load("sd_teacher_clean.json"))
row("SD1.4 LoRA r4  12.5k", load("sd_r4_12500.json"), SD)
row("SD1.4 LoRA r32 12.5k", load("sd_student_r32.json"), SD)
row("SD1.4 full FT (val-MSE ES)", load("sd_fullft.json"), SD)
for m in ["r4", "r16", "r32", "full"]:
    row(f"BK-SDM-small {m:4s} 12.5k", load(f"bk_{m}.json"), None)
    row(f"BK-SDM-small {m:4s} 20k", load(f"bk20k_{m}.json"), None)
row("PixArt-a r32 20k (newCOCO)", load("pixart512_student.json"), load("pixart512_unadapted.json"))
row("SANA-0.6B r32 20k (newCOCO)", load("sana600m_student.json"), load("sana600m_unadapted.json"))
row("Janus-Pro r32 12.5k", load("jr32_student_test.json"), load("jr32_base_test.json"))
row("Janus-Pro r4  12.5k", np.load(f"{D}/j_student_r4.npz")['coordinates'], load("jr32_base_test.json"))
row("codec teacher 1200 (own carrier)", load("jc32_teacher_test.json"), load("sd_teacher_clean.json"), "null=refine600-carrier clean; indicative only")
row("codec teacher -> Janus r32", load("jc32_student_test.json"), load("jc32_base_test.json"))

section("2. LAUNDERING: SD1.4 r4 20k students trained on MANIPULATED teacher images; student outputs unmodified")
for a in ["flip", "rotation15", "crop75", "drop96", "gaussian005", "brightness07", "blur15"]:
    row(f"train on {a}", load(f"m4_{a}.json"), SD)

section("3. TEACHER IMAGE ROBUSTNESS (attack applied to refine600 outputs). P2 null = clean SD2.1 test WITHOUT attack (attacked-clean null not saved)")
CL = load("sd_teacher_clean.json")
row("no attack", load("sd_teacher_wm.json"), CL)
ar = np.load(f"{D}/ar_main.npz")
row("resize 512->384->512", ar['wm_resize'], ar['clean_resize'], "attacked-clean null")
row("resize + Janus hard VQ", ar['wm_ar'], ar['clean_ar'], "attacked-clean null")
row("JPEG q25", load("jpeg_teacher.json"), CL)
for a in ["rotation", "crop75", "drop64", "salt_pepper05", "gaussian01", "brightness6", "blur15"]:
    row(f"SERUM-setting {a}", load(f"tm_{a}.json"), CL)
def sev(pattern):
    for f in sorted(glob.glob(f"{D}/sev/*/{pattern}"), key=lambda p: float(p.split('_')[-1][:-5])):
        name = f.split('before_test_')[-1][:-5]
        row(f"sweep {name}", load(f.replace(D + '/', '')), CL)
for p in ["before_test_rotation_*.json", "before_test_crop_*.json", "before_test_drop_keep_*.json", "before_test_gaussian_clip_*.json"]:
    sev(p)
