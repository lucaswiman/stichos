"""CPU check: (1) which part of the depth-fusion layer carries the label fix and the collapse; (2) is the fix essentially ONE direction shared by all regions?
   (move the depth-fusion weights along the mean of label-fitted updates from OTHER regions only)."""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, os, weave_copy as WC, dense_lib as DL
torch.set_num_threads(4); out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
m,tp,base=load(); names=[n for n,_ in tp]; zero={n:torch.zeros_like(base[n]) for n in names}
def sd_delta(path): sd=torch.load(path,map_location="cpu"); return {n:sd[n].float()-base[n] for n in names}
def A2(r): return f"{S}/A2" if r=="r1" else f"{S}/A2_{r}"
def only(d,pred): return {n:(v if pred(n) else torch.zeros_like(v)) for n,v in d.items()}
def vec2d(v):   # flat vector over all 35,073 weights (order of deltas.json keys) -> dict
    J=json.load(open(f"{out}/deltas.json")); keys=J["keys"]; sizes=J["sizes"]; off=np.cumsum([0]+sizes); return {k:torch.from_numpy(v[off[i]:off[i+1]].astype(np.float32)).view_as(base[k]) for i,k in enumerate(keys)}
def crop_for(r, n=2):
    ct=np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy",mmap_mode="r"); C=DL.canon(r)
    c=sorted(((float((C[y:y+1024,x:x+1024]>0.5).mean()),y,x) for y in range(0,2049,512) for x in range(0,2049,512) if (np.asarray(ct[y:y+1024:16,x:x+1024:16]).max(-1)>0).mean()>0.99), reverse=True); o=[]
    for f,y,x in c:
        if all(abs(y-yy)>=1024 or abs(x-xx)>=1024 for _,yy,xx in o): o.append((f,y,x))
        if len(o)==n: break
    return ct,C,o
def scorer(ct,C,y0,x0):
    Cb=cv2.GaussianBlur(C[y0:y0+1024,x0:x0+1024],(0,0),10); W=WC.weave_images(np.ascontiguousarray(ct[y0:y0+1024,x0:x0+1024]))
    def f(P):
        Pb=cv2.GaussianBlur(P,(0,0),10); return float(np.mean([np.corrcoef(Pb[i:i+512,j:j+512].ravel()[::7],Cb[i:i+512,j:j+512].ravel()[::7])[0,1] for i in (0,512) for j in (0,512)])), WC.index(P,W)[0]
    return f
X=np.load(f"{out}/deltas2.npy"); rows=json.load(open(f"{out}/deltas2.json")); K=np.array([r["kind"] for r in rows]); reg=np.array([r["reg"] for r in rows])
J=json.load(open(f"{out}/deltas.json")); keys=J["keys"]; sizes=J["sizes"]; off=np.cumsum([0]+sizes); dfmask=np.zeros(X.shape[1],bool)
for i,k in enumerate(keys):
    if k.startswith("depth_fusion"): dfmask[off[i]:off[i+1]]=True
t0=time.time()
def run(r,SETS):
    ct,C,crops=crop_for(r,2); cps=[np.ascontiguousarray(ct[y:y+1024,x:x+1024]) for _,y,x in crops]; fs=[scorer(ct,C,y,x) for _,y,x in crops]; b=None
    for nm,d in SETS:
        set_delta(tp,base,d); sc=[f(crop_map(m,c)) for f,c in zip(fs,cps)]; ag=float(np.mean([s[0] for s in sc])); wv=float(np.mean([s[1] for s in sc])); b=ag if b is None else b
        print(f"  {nm:74s} |update| {float(np.sqrt(sum(float(v.pow(2).sum()) for v in d.values()))):.2f}  agreement {ag:.3f} ({ag-b:+.3f})  weave-copy {wv:.3f}   [{time.time()-t0:.0f}s]",flush=True)
for r in ("r2","r3"):
    mL=(K=="labels")&(reg!=r); mean_other=(X[mL]*dfmask[None]).mean(0); nrm=np.linalg.norm(mean_other); typ=np.mean(np.linalg.norm(X[mL]*dfmask[None],axis=1))
    print(f"\n== {r}: mean of {mL.sum()} label-fitted updates from the OTHER regions, depth-fusion part: length {nrm:.2f} (a single run: {typ:.2f})",flush=True)
    SETS=[("start",zero)]+[(f"along the mean label direction of other regions, length {s:.1f}",vec2d(mean_other/nrm*s)) for s in (0.3,0.6,1.0,1.5)]
    # random direction of the same length inside the layer (control)
    g=np.random.default_rng(0).standard_normal(X.shape[1])*dfmask; SETS+=[("random direction inside the layer, length 1.0 (control)",vec2d(g/np.linalg.norm(g)*1.0))]
    run(r,SETS)
dl=sd_delta(f"{A2('r2')}/oracle_s0_n10/step100.pt"); dc=sd_delta(f"{A2('r2')}/ls_s0_grad_foldA/step100.pt")
P=[("first 3x3x3 filters only (432 weights)",lambda n:n=="depth_fusion.features.0.weight"),("second 3x3x3 filters only (6,912)",lambda n:n=="depth_fusion.features.3.weight"),("layer's norms + depth attention only (81)",lambda n:n.startswith("depth_fusion") and "features.0.weight" not in n and "features.3.weight" not in n)]
print("\n== r2: parts of the depth-fusion layer",flush=True)
run("r2",[("start",zero)]+[("10 traced letters: "+g,only(dl,p)) for g,p in P]+[("LetterSeg-gradient collapse: "+g,only(dc,p)) for g,p in P])
