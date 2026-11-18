"""S1.4: per-512px-cell depth-level selection maximising D2 (folds 0-2); real vs cell-permuted null."""
import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/joint_unroll")
import s16_lib as L
C = L.C; E = C.E
from e3_score import full_sig
shifts=[-23,-12,0,12,24]; M=f"{C.S1}/maps"; Ps=np.stack([np.load(f"{M}/R0_s{s}.npy") for s in shifts]); sz=2048; n=94; cs=512; nc=4
d2=C.d2_models(); W=[(i,j,64) for i in range(0,n-64+1,10) for j in range(0,n-64+1,10)]
feather=np.ones((cs,cs),np.float32)
def comp(choice,Ps_):
    out=np.zeros((sz,sz),np.float32); wsum=np.zeros((sz,sz),np.float32)
    ww=np.minimum(np.minimum(np.arange(cs)[:,None],cs-1-np.arange(cs)[:,None]),np.minimum(np.arange(cs)[None],cs-1-np.arange(cs)[None]))/64.0
    ww=np.clip(ww,0,1)*0.98+0.02
    # cell-centred feathering via blending extended by 64px: simple approach = Gaussian-smoothed one-hot weights
    for k,s in enumerate(shifts):
        w=np.kron((choice==k).astype(np.float32),np.ones((cs,cs),np.float32)); w=cv2.GaussianBlur(w,(0,0),24); out+=w*Ps_[k]; wsum+=w
    return out/np.maximum(wsum,1e-6)
def score(P,folds): 
    Pw=cv2.resize(P,(n,n),interpolation=cv2.INTER_AREA).astype(np.float32); return C.d2_frame_scores(d2,Pw,W,folds).mean()
def run(perm,tag):
    Pp=Ps if perm is None else np.stack([L.cell_permute(p,perm,sz) for p in Ps])
    truth=L.Truth(*L.R0,perm=perm)
    choice=np.full((nc,nc),2); base=comp(choice,Pp); best=score(base,(0,1,2))
    for ps in range(3):
        for i in range(nc):
            for j in range(nc):
                bk=choice[i,j]
                for k in range(5):
                    if k==choice[i,j]: continue
                    c2=choice.copy(); c2[i,j]=k; v=score(comp(c2,Pp),(0,1,2))
                    if v>best+1e-9: best=v; bk=k
                choice[i,j]=bk
        print(tag,"pass",ps,best,flush=True)
    opt=comp(choice,Pp)
    def met(P):
        Pw=cv2.resize(P,(n,n),interpolation=cv2.INTER_AREA).astype(np.float32); t=truth.metrics(P)
        t.update(D2_f012=score(P,(0,1,2)),D2_f34=score(P,(3,4)),B2=float(np.mean([full_sig(np.ascontiguousarray(Pw[i:i+h,j:j+h]),np.ones((h,h),bool),False,0.0)["B2"] for i,j,h in W])),T10=float(C.letter_t10(Pw,[(0,0,n)])[0]),ink=float((P>0.5).mean())); return t
    b=met(base); a=met(opt); cv2.imwrite(f"{C.S1}/s14_{tag}_before_after.png",(np.concatenate([base,opt],1)*255).astype(np.uint8))
    return dict(choice=choice.tolist(),before=b,after=a)
res=dict(real=run(None,"real"),null=run(L.cell_perm(sz,seed=2,cell=cs),"null"))
json.dump(res,open(f"{C.S1}/s14.json","w"),indent=1,default=float)
md=["| metric | real before | real after | real delta | null before | null after | null delta |","|---|---|---|---|---|---|---|"]
for k in ("D2_f012","D2_f34","B2","T10","AP","r_ink3d","ink"):
    r=res["real"];nl=res["null"]; md.append(f"| {k} | {r['before'][k]:.4f} | {r['after'][k]:.4f} | {r['after'][k]-r['before'][k]:+.4f} | {nl['before'][k]:.4f} | {nl['after'][k]:.4f} | {nl['after'][k]-nl['before'][k]:+.4f} |")
open(f"{C.S1}/s14_table.md","w").write("\n".join(md)+"\n"); print("\n".join(md))
