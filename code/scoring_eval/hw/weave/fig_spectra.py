import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from wlib import *; from weave_index import *
T=512; res={}
def avgspec(imgs,pitch):
    S=0;n=0
    for im,p in zip(imgs,pitch): s,k=spectrum(im,T); S=S+s/k; n+=1
    return S/n
def angprof(S,pitch):
    f=np.fft.fftfreq(T); fx,fy=np.meshgrid(f,f); r=np.hypot(fx,fy); ang=np.degrees(np.arctan2(fy,fx))%180
    inb=(r>=6*pitch/1000)&(r<=25*pitch/1000); ring=np.round(r*T).astype(int); nb=ring.max()+1; rm=np.bincount(ring[inb],S[inb],minlength=nb)/np.maximum(np.bincount(ring[inb],minlength=nb),1)
    Z=np.where(inb,S/np.maximum(rm[ring],1e-30),np.nan)
    edges=np.arange(0,181,1.0); prof=np.array([np.nanmean(Z[(ang>=a)&(ang<a+1)&inb]) for a in edges[:-1]])
    return prof
def peaks(prof):
    k=np.ones(3)/3; ps=np.convolve(np.r_[prof[-1:],prof,prof[:1]],k,"valid")
    h=np.r_[np.arange(0,16),np.arange(165,180)]; v=np.arange(75,106)
    ih=h[np.argmax(ps[h])]; iv=v[np.argmax(ps[v])]; ih=ih-180 if ih>90 else ih
    bg=np.median(prof); return dict(vert_fibre_axis_deg=float(ih+0.5),vert_contrast=float(ps[ih%180]/bg),horiz_fibre_axis_deg=float(iv+0.5),horiz_contrast=float(ps[iv]/bg))
def ridge_vs_f(S,pitch):
    f=np.fft.fftfreq(T); fx,fy=np.meshgrid(f,f); r=np.hypot(fx,fy); ang=np.degrees(np.arctan2(fy,fx))
    d=np.abs(((ang+45)%90)-45); out=[]
    fr=np.arange(2,min(52,0.5*1000/pitch),2.0)
    for c in fr:
        m=(r*1000/pitch>=c)&(r*1000/pitch<c+2); out.append(S[m&(d<=5)].mean()/S[m&(d>=15)].mean())
    return fr+1,np.array(out)
ct=load_r1("ct"); 
ct2=np.load(f"{R}/outputs/scorer_loss/pilot_r2/s1_ds4_16pl.npy",mmap_mode="r")
src={}
src["R1 CT (mean of 16 planes)"]=([ct[:,:,p].astype(np.float32) for p in range(16)],[9.6]*16)
src["R1 CT plane 8"]=([ct[:,:,8].astype(np.float32)],[9.6])
src["R1 standard model"]=([load_r1("std")],[9.6]); src["R1 weak model (none)"]=([load_r1("none/map000")],[9.6])
src["R1 collapsed (ent_s0 step100)"]=([load_r1("ent_s0/map100")],[9.6]); src["R1 oracle_s0 step100"]=([load_r1("oracle_s0/map100")],[9.6])
src["R2 CT (mean of 16 planes)"]=([np.asarray(ct2[:,:,p]).astype(np.float32) for p in range(16)],[9.6]*16)
src["R2 standard (canon)"]=([np.load(f"{R}/outputs/scorer_loss/pilot_r2/canon.npy").astype(np.float32)],[9.6]); src["R2 weak model (none)"]=([np.load(f"{R}/outputs/scorer_loss/A2_r2/none/map000.npy").astype(np.float32)],[9.6])
fr=json.load(open(f"{R}/outputs/scoring_eval/L3/frames.json")); pit=[f["pitch"] for f in fr]
sc=["0814"]*16+["0841"]*16+["0009B"]*16
for nm,fn in (("public model E6/base",f"{R}/outputs/scoring_eval/E6/maps/base.npy"),("early ladder L3/main_s30",f"{R}/outputs/scoring_eval/L3/maps/main_s30.npy"),("late ladder L3/main_s1200",f"{R}/outputs/scoring_eval/L3/maps/main_s1200.npy")):
    P=np.load(fn).astype(np.float32)
    for s in ("0814","0841","0009B"):
        ii=[i for i in range(48) if sc[i]==s]; src[f"{nm} [scroll {s}]"]=([P[i] for i in ii],[pit[i] for i in ii])
n=len(src); cols=4; rows=int(np.ceil(n/cols)); fig,ax=plt.subplots(rows,cols,figsize=(4.2*cols,4*rows)); ax=ax.ravel()
fig2,ax2=plt.subplots(1,2,figsize=(14,4.5)); table={}
for i,(nm,(imgs,pits)) in enumerate(src.items()):
    p=float(np.mean(pits)); S=avgspec(imgs,pits); Sh=np.fft.fftshift(S); nyq=0.5*1000/p
    ext=[-nyq,nyq,nyq,-nyq]; lim=np.log10(Sh+1e-20); vmax=np.percentile(lim,99.9); 
    ax[i].imshow(lim,extent=ext,vmin=vmax-5,vmax=vmax,cmap="magma"); ax[i].set_title(nm,fontsize=8); ax[i].set_xlabel("fx cycles/mm"); ax[i].set_ylabel("fy cycles/mm")
    pr=angprof(S,p); pk=peaks(pr); fx_,rv=ridge_vs_f(S,p); ok=(fx_<=40)&(fx_>=4); j=np.argmax(np.where(ok,rv,0)); pk["peak_ridge_ratio"]=float(rv[j]); pk["peak_ridge_freq_cyc_mm"]=float(fx_[j]); pk["period_um_at_peak"]=float(1000/fx_[j]); pk["nyquist_ridge_ratio"]=float(rv[-1])
    pk["W"]=float(weave_index(imgs[0],p,S=S*1) ) if False else float((get_mask(T,p)[0]*S).sum()/(get_mask(T,p)[1]*S).sum()); table[nm]=pk
    if "plane 8" in nm or "weak" in nm or "standard" in nm or "collapsed" in nm or "CT (mean" in nm and "R1" in nm or "ladder L3/main_s30 [scroll 0814]" in nm or "E6/base [scroll 0814]" in nm:
        ax2[0].plot(np.arange(180)+.5,pr,label=nm); ax2[1].plot(fx_,rv,label=nm)
ax2[0].set_xlabel("orientation of spectral energy (deg; 0 = fx axis = vertical fibres, 90 = fy axis = horizontal fibres)"); ax2[0].set_ylabel("power / ring mean, band 6-25 cyc/mm"); ax2[0].legend(fontsize=6)
ax2[1].set_xlabel("spatial frequency cycles/mm"); ax2[1].set_ylabel("axis-wedge power / off-axis power"); ax2[1].legend(fontsize=6)
for j in range(i+1,len(ax)): ax[j].axis("off")
fig.tight_layout(); fig.savefig(f"{OUT}/spectra_all.png",dpi=90); fig2.tight_layout(); fig2.savefig(f"{OUT}/spectra_profiles.png",dpi=100)
json.dump(table,open(f"{OUT}/q1_table.json","w"),indent=1)
for k,v in table.items(): print(f"{k:50s}", {a:round(b,2) for a,b in v.items()})
