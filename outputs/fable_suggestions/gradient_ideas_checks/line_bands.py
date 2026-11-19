"""Comb fit: with the prior that lines of writing repeat at a constant pitch, can pitch and phase be recovered from the weak map?"""
import sys, numpy as np, cv2
sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss"); import dense_lib as DL
S=DL.S; cv2.setNumThreads(4)
def rot(img,a):
    h,w=img.shape; M=cv2.getRotationMatrix2D((w/2,h/2),a,1.0); return cv2.warpAffine(img,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=np.nan)
def prof(img,valid,a,x0=256,x1=-256):
    r=rot(np.where(valid,img,np.nan).astype(np.float32),a); cnt=np.isfinite(r[:,x0:x1]).mean(1); p=np.nanmean(r[:,x0:x1],1) if True else None; p[cnt<0.3]=np.nan; return p
def comb(p,pitches):
    ok=np.isfinite(p); y=np.arange(len(p))[ok]; q=p[ok]; q=q-cv2.GaussianBlur(q[:,None].astype(np.float32),(0,0),400)[:,0]; q=q/ (q.std()+1e-9); best=(0,0,0)
    for pt in pitches:
        w=2*np.pi*y/pt; c=(q*np.cos(w)).mean(); s=(q*np.sin(w)).mean(); a=2*np.hypot(c,s)
        if a>best[0]: best=(a,pt,np.arctan2(s,c))
    return best   # amplitude (in sd units), pitch px, phase
import warnings; warnings.filterwarnings("ignore")
pitches=np.arange(560,860,4)  # 5.4 - 8.3 mm
print("region | standard map: angle, pitch mm, comb amplitude | weak map (blur 0.15 mm): angle, pitch mm, amplitude | phase error of the weak comb at the standard pitch+angle (mm; half pitch = worst) | weak comb using its own angle+pitch: mean true ink in predicted line bands / gap bands (ratio)")
for r in ["r1","r2","r3","r4","r5","r6","r7","r8","r9"]:
    P=np.load(f"{S}/wtl/P0_{r}.npy").astype(np.float32); C=DL.canon(r); ct=np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy",mmap_mode="r"); ne=np.asarray(ct[:,:,::4]).max(-1)>0
    Pb=cv2.GaussianBlur(P,(0,0),16); angs=np.arange(-4,4.01,0.5)
    fs=[comb(prof(C,ne,a),pitches) for a in angs]; i=int(np.argmax([f[0] for f in fs])); As,ps,phs=fs[i]; a_s=angs[i]
    fw=[comb(prof(Pb,ne,a),pitches) for a in angs]; j=int(np.argmax([f[0] for f in fw])); Aw,pw,phw=fw[j]; a_w=angs[j]
    # weak phase at the standard's pitch and angle
    _,_,phw_s=comb(prof(Pb,ne,a_s),[ps]); dphi=np.angle(np.exp(1j*(phw_s-phs))); err=abs(dphi)/(2*np.pi)*ps*0.0096
    # predicted bands from the weak comb (own angle, pitch): line band = cos(2 pi y/p - phase) > 0
    H,W=P.shape; yy=np.arange(H,dtype=np.float32); band=(np.cos(2*np.pi*yy/pw-phw)>0); B=np.repeat(band[:,None],W,1).astype(np.float32); B=np.nan_to_num(rot(B,-a_w),nan=0.5)
    inner=np.zeros_like(ne); inner[300:-300,300:-300]=True; v=ne&inner; ink=(C>0.5)
    li=ink[v&(B>0.5)].mean(); gi=ink[v&(B<0.5)].mean()
    print(f"{r} | {a_s:+.1f}, {ps*0.0096:.2f}, {As:.2f} | {a_w:+.1f}, {pw*0.0096:.2f}, {Aw:.2f} | {err:.2f} of {ps*0.0096/2:.2f} | {li:.3f} / {gi:.3f} ({li/max(gi,1e-6):.1f}x)",flush=True)
