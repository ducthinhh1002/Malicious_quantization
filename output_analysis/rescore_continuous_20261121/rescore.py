import json,sys,numpy as np
from scipy.stats import norm
D=sys.argv[1]; rng=np.random.default_rng(0)
def jl(f):
    d=json.load(open(f"{D}/{f}"))
    return np.array([r['coordinates'] if isinstance(r,dict) else r for r in d],dtype=np.float64)
ar=np.load(f"{D}/ar_main.npz"); s=ar['signs'].astype(np.float64)
js=np.load(f"{D}/j_student_r4.npz"); assert (js['signs']==ar['signs']).all()
# sanity: stored score == mean(sign*coord)
d=json.load(open(f"{D}/sd_teacher_wm.json")); c=np.array([r['coordinates'] for r in d]); sc=np.array([r['score'] for r in d])
print("sign check max|score-mean(s*q)| =",np.abs((c*s).mean(1)-sc).max())
cal=jl("sd_cleancal.json")
POS={"teacher native (SD run)":jl("sd_teacher_wm.json"),"SD1.4 r32 student":jl("sd_student_r32.json"),
 "teacher native (AR audit)":ar['wm_native'],"teacher resize384":ar['wm_resize'],"teacher resize+VQ":ar['wm_ar'],
 "Janus r4 student":js['coordinates'],"teacher JPEG25":jl("jpeg_teacher.json"),
 "BK-SDM r4":jl("bk_r4.json"),"BK-SDM r16":jl("bk_r16.json"),"BK-SDM r32":jl("bk_r32.json"),"BK-SDM full":jl("bk_full.json"),
 "PixArt student":jl("pixart512_student.json"),"SANA student":jl("sana600m_student.json")}
NEG={"clean teacher test":jl("sd_teacher_clean.json"),"SD1.4 unadapted":jl("sd_unadapted.json"),
 "clean native (AR)":ar['clean_native'],"clean resize+VQ":ar['clean_ar'],
 "PixArt unadapted":jl("pixart512_unadapted.json"),"SANA unadapted":jl("sana600m_unadapted.json")}
def groups(x,n,parts=100):
    if n==1: return x
    out=[]
    for _ in range(parts):
        p=rng.permutation(len(x))[:len(x)//n*n].reshape(-1,n); out.append(x[p].mean(1))
    return np.concatenate(out)
NS=[1,2,4,8,16,32]
# calibrated thresholds at 1% FPR from 5000 clean-teacher calibration images
thrT={};thrB={}
for n in NS:
    g=groups(cal,n); T=(g*s).mean(1); B=((g>=0)==(s>0)).sum(1)
    thrT[n]=np.quantile(T,.99,method='higher'); thrB[n]=np.quantile(B,.99,method='higher')
def signflip_z(g): # key-randomisation null: z = sum s q / ||q||
    return (g*s).sum(1)/np.linalg.norm(g,axis=1)
print("\n=== A. per-image shift (signed coordinate mean), BA, retention vs teacher ===")
ref=(POS["teacher native (SD run)"]*s).mean()
print(f"{'set':28s} {'shift':>6s} {'BA%':>6s} {'Phi(shift)%':>11s} {'retain%':>8s} {'sd(T1)':>7s} {'bits<0':>6s}")
for k,x in {**POS,**NEG}.items():
    sq=x*s; d=sq.mean(); ba=(sq>=0).mean()*100
    print(f"{k:28s} {d:6.3f} {ba:6.2f} {norm.cdf(d/sq.std())*100:11.2f} {d/ref*100:8.1f} {sq.mean(1).std():7.3f} {(sq.mean(0)<0).sum():6d}")
print("\n=== B. TPR@1%FPR (threshold from clean-teacher calibration, same n). cont = T_n ; bit = bit-match count ===")
print(f"{'set':28s} "+" ".join(f"n={n:<2d} cont/bit " for n in NS))
for k,x in {**POS,**NEG}.items():
    row=[]
    for n in NS:
        g=groups(x,n); T=(g*s).mean(1); B=((g>=0)==(s>0)).sum(1)
        row.append(f"{(T>thrT[n]).mean()*100:5.1f}/{(B>thrB[n]).mean()*100:5.1f} ")
    print(f"{k:28s} "+"  ".join(row))
print("\n=== C. key sign-flip test (no calibration set). fraction with one-sided p<0.01 (z>2.326) ; median z ===")
print(f"{'set':28s} "+" ".join(f"   n={n:<2d}      " for n in NS))
for k,x in {**POS,**NEG}.items():
    row=[]
    for n in NS:
        z=signflip_z(groups(x,n)); row.append(f"{(z>2.326).mean()*100:5.1f} (z{np.median(z):5.2f})")
    print(f"{k:28s} "+" ".join(row))
print("\nthresholds T_n:",{n:round(float(v),4) for n,v in thrT.items()}," bit:",{n:int(v) for n,v in thrB.items()})
# validity of sign-flip null: random keys on negatives
x=NEG["SD1.4 unadapted"]; fp=[]
for _ in range(2000):
    r=rng.choice([-1.,1.],32); g=x.mean(0); fp.append((g*r).sum()/np.linalg.norm(g)>2.326)
print("sign-flip FPR over 2000 random keys, SD1.4 unadapted all-1000 mean:",np.mean(fp))
