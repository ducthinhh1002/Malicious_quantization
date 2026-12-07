import json,sys,numpy as np
D=sys.argv[1]; rng=np.random.default_rng(1)
def jl(f): return np.array([r['coordinates'] if isinstance(r,dict) else r for r in json.load(open(f"{D}/{f}"))],dtype=np.float64)
s=np.load(f"{D}/ar_main.npz")['signs'].astype(float)
def T(x): return (x*s).mean(1)
def grp(t,n,parts=200):
    if n==1: return t
    return np.concatenate([t[rng.permutation(len(t))[:len(t)//n*n].reshape(-1,n)].mean(1) for _ in range(parts)])
def tpr(pos,neg,n):  # threshold = 99th pct of matched-base negatives at same n
    th=np.quantile(grp(neg,n),.99,method='higher'); return (grp(pos,n)>th).mean()*100
print("=== 1. students trained on MANIPULATED teacher images (SD1.4 r4, 20k). outputs unmodified. threshold from SD1.4 unadapted ===")
base=T(jl("m4_unadapted.json")); tea=T(jl("sd_teacher_wm.json")).mean()
print(f"{'train attack':14s} {'shift':>6s} {'net':>6s} {'retain%':>7s} {'BA%':>6s} | TPR@1% cont n=1 / n=4 / n=16 | paired n=1")
for a in ["flip","rotation15","crop75","drop96","gaussian005","brightness07","blur15"]:
    x=jl(f"m4_{a}.json"); t=T(x); d=t-base   # same prompts & seeds -> paired difference
    # paired test: threshold from null of paired diffs = base split-half surrogate not available; use sign-symmetric null of base-centered diffs
    zp=d.mean()/d.std()
    print(f"{a:14s} {t.mean():6.3f} {t.mean()-base.mean():6.3f} {(t.mean()-base.mean())/tea*100:7.1f} {((x*s)>=0).mean()*100:6.2f} |   {tpr(t,base,1):5.1f} / {tpr(t,base,4):5.1f} / {tpr(t,base,16):5.1f}      | d'unpaired {(t.mean()-base.mean())/base.std():.2f} paired {zp:.2f} corr {np.corrcoef(t,base)[0,1]:.2f}")
print("\n=== 2. paired (same prompt+seed) student vs its own unadapted base ===")
for k,f,b in [("SD1.4 r32","sd_student_r32.json","sd_unadapted.json"),("PixArt","pixart512_student.json","pixart512_unadapted.json"),("SANA","sana600m_student.json","sana600m_unadapted.json"),("teacher wm vs clean","sd_teacher_wm.json","sd_teacher_clean.json")]:
    t,b0=T(jl(f)),T(jl(b)); d=t-b0
    print(f"{k:20s} net {d.mean():.3f}  d' unpaired(vs base sd) {d.mean()/b0.std():.2f}  paired {d.mean()/d.std():.2f}  corr(student,base) {np.corrcoef(t,b0)[0,1]:.2f} | base-matched TPR@1% n=1 {tpr(t,b0,1):.1f} n=4 {tpr(t,b0,4):.1f} n=16 {tpr(t,b0,16):.1f}")
print("\n=== 3. codec-carrier teacher (1200 steps) training trend ===")
R=[json.loads(l) for l in open(sys.argv[2])]; nat=[r for r in R if r.get('native_active')]
print("steps",len(R),"native",len(nat)); ks=[k for k in nat[0] if isinstance(nat[0][k],(int,float)) and not isinstance(nat[0][k],bool)]
def q4(k):
    x=np.array([r[k] for r in nat if r.get(k) is not None],float); n=len(x)//4; return [round(float(x[i*n:(i+1)*n].mean()),3) for i in range(4)]
for k in ks:
    if any(w in k for w in ['score','deficit','lpips','margin','ba','bit','jpeg','struct']): print(f"  {k:28s} quarters {q4(k)}")
ps=[r['optimizer_step'] for r in nat if 'norm_before' in r['optimizer_step']]
print("  projection norm ratio mean %.4f, active frac %.3f"%(np.mean([p['norm_after']/p['norm_before'] for p in ps]),np.mean([len(p.get('active',[]))>0 for p in ps])))
print("\n=== 4. refine600 quality term magnitudes (per native sample) ===")
R=[json.loads(l) for l in open(sys.argv[3])]; S=[x for r in R if r.get('native_active') for x in r['native_samples']]
lp,px,st=[np.mean([x[k] for x in S]) for k in ['lpips','pixel','structure_distance']]
print(f"  LPIPS {lp:.3f} | 0.1*pixelMSE {0.1*px:.4f} | 0.25*(1-MS-SSIM) {0.25*st:.3f}  -> shares {lp/(lp+.1*px+.25*st)*100:.0f}% / {.1*px/(lp+.1*px+.25*st)*100:.0f}% / {.25*st/(lp+.1*px+.25*st)*100:.0f}%")
print("  corr(LPIPS, 1-MS-SSIM) across samples: %.2f ; corr(LPIPS,pixel) %.2f"%(np.corrcoef([x['lpips'] for x in S],[x['structure_distance'] for x in S])[0,1],np.corrcoef([x['lpips'] for x in S],[x['pixel'] for x in S])[0,1]))
