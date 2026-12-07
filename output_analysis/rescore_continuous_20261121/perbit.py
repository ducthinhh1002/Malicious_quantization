import json,sys,numpy as np
D=sys.argv[1]
def jl(f): return np.array([r['coordinates'] if isinstance(r,dict) else r for r in json.load(open(f"{D}/{f}"))],dtype=np.float64)
ar=np.load(f"{D}/ar_main.npz"); s=ar['signs'].astype(float)
cn,cr,ca,wn,wr,wa=[ar[k]*s for k in ['clean_native','clean_resize','clean_ar','wm_native','wm_resize','wm_ar']]
print("paired signal (wm-clean, same prompt/seed) mean per coord, averaged over 32:")
for name,a,b in [("native",wn,cn),("resize384",wr,cr),("resize+VQ",wa,ca)]:
    d=(a-b); print(f" {name:10s} paired shift {d.mean():.3f}  | clean bias {b.mean():+.3f} | clean coord sd {b.std(0).mean():.3f} | per-bit shift min {d.mean(0).min():+.3f} max {d.mean(0).max():.3f}")
# channel perturbation on clean images, relative to clean variance
for name,b in [("resize384",cr),("resize+VQ",ca)]:
    e=b-cn; print(f" clean perturbation {name}: E|e|^2/var = {(e**2).mean()/cn.var(0).mean():.3f}; corr(clean,chan) mean over bits {np.mean([np.corrcoef(cn[:,j],b[:,j])[0,1] for j in range(32)]):.3f}")
# does the per-image watermark displacement survive the channel? corr of per-image paired displacement
dn=wn-cn; da=wa-ca
print(" corr(per-image displacement native vs VQ), mean over bits:",np.mean([np.corrcoef(dn[:,j],da[:,j])[0,1] for j in range(32)]).round(3))
print(" attenuation per bit (VQ paired shift / native paired shift): quantiles",np.quantile(da.mean(0)/dn.mean(0),[0,.25,.5,.75,1]).round(2))
# optimal linear detector inside the 32-dim space after channel: Fisher direction vs equal weights
def snr(x_pos,x_neg,w): 
    t1=x_pos@w; t0=x_neg@w; return (t1.mean()-t0.mean())/t0.std()
for name,a,b in [("native",wn,cn),("resize+VQ",wa,ca)]:
    half=500; mu=a[:half].mean(0)-b[:half].mean(0); C=np.cov(b[:half].T)+1e-3*np.eye(32)
    w=np.linalg.solve(C,mu)
    print(f" {name:10s} per-image d' equal-weight {snr(a[half:],b[half:],np.ones(32)):.2f}  | Fisher (fit on other half) {snr(a[half:],b[half:],w):.2f}")
# students: per-bit shift vs teacher per-bit shift (is transfer uniform across bits?)
T=jl("sd_teacher_wm.json")*s; tc=jl("sd_teacher_clean.json")*s
print("\nper-bit transfer: corr over the 32 bits between teacher per-bit shift and student per-bit shift; ratio of means")
for k,f,base in [("SD1.4 r32","sd_student_r32.json","sd_unadapted.json"),("PixArt","pixart512_student.json","pixart512_unadapted.json"),("SANA","sana600m_student.json","sana600m_unadapted.json"),("BK r32","bk_r32.json",None),("JPEG25 teacher","jpeg_teacher.json",None)]:
    x=jl(f)*s; b=jl(base)*s if base else None
    sh=x.mean(0)-(b.mean(0) if base else 0); tsh=T.mean(0)-tc.mean(0)
    print(f" {k:15s} net shift {sh.mean():.3f} retain {sh.mean()/tsh.mean()*100:5.1f}%  corr_bits {np.corrcoef(sh,tsh)[0,1]:+.2f}  bits with net shift<0: {(sh<0).sum()}  base bias {0 if b is None else b.mean():+.3f}")
print(" teacher per-bit shift: min %.2f median %.2f max %.2f ; teacher wm coord sd %.2f vs clean sd %.2f"%(tsh.min(),np.median(tsh),tsh.max(),T.std(0).mean(),tc.std(0).mean()))
# correlation structure of clean coords (independence assumption)
C=np.corrcoef(jl("sd_cleancal.json").T); off=C[~np.eye(32,dtype=bool)]
print(" clean coord correlations: mean|r| %.3f max|r| %.3f ; eff. dims (participation ratio) %.1f"%(np.abs(off).mean(),np.abs(off).max(),np.trace(C)**2/np.sum(C*C)))
