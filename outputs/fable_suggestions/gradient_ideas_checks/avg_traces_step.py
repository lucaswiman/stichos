"""CPU check: step along the across-region average of label-free tracing updates (depth-fusion weights only), with and without an agreement-based weighting. Crops of r3, r4, r6."""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, os, weave_copy as WC, dense_lib as DL
torch.set_num_threads(5); out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
m,tp,base=load(); names=[n for n,_ in tp]; zero={n:torch.zeros_like(base[n]) for n in names}
J=json.load(open(f"{out}/deltas.json")); keys=J["keys"]; sizes=J["sizes"]; off=np.cumsum([0]+sizes); dfmask=np.zeros(off[-1],bool)
for i,k in enumerate(keys):
    if k.startswith("depth_fusion"): dfmask[off[i]:off[i+1]]=True
def vec2d(v): return {k:torch.from_numpy(v[off[i]:off[i+1]].astype(np.float32)).view_as(base[k]) for i,k in enumerate(keys)}
X=np.load(f"{out}/deltas2.npy")*dfmask[None]; rows=json.load(open(f"{out}/deltas2.json")); K=np.array([r["kind"] for r in rows]); reg=np.array([r["reg"] for r in rows]); nm=np.array([r["name"] for r in rows])
T=np.where(np.isin(K,["traces","traces_online"])&(np.char.find(nm,"strict")<0))[0]; regs=sorted(set(reg[T])); M={r:X[[i for i in T if reg[i]==r]].mean(0) for r in regs}
def unit(v): return v/np.linalg.norm(v)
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
t0=time.time()
for r in ("r3","r4","r6"):
    oth=[q for q in regs if q!=r]                      # the held-out region's own fits are never used
    mean_o=np.mean([M[q] for q in oth],0)
    # agreement of each remaining region's mean update with the mean of the others (label-free); weight by it, and drop the least agreeing one
    ag={q:float(unit(M[q])@unit(np.mean([M[p] for p in oth if p!=q],0))) for q in oth}; w=np.array([max(ag[q],0) for q in oth]); wmean=np.sum([wi*unit(M[q]) for wi,q in zip(w,oth)],0); drop=min(ag,key=ag.get); mean_d=np.mean([M[q] for q in oth if q!=drop],0)
    top2=sorted(ag,key=ag.get)[-2:]; mean_t=np.mean([M[q] for q in top2],0)
    print(f"\n== {r}: tracing updates of the other five regions; agreement of each with the rest: "+", ".join(f"{q} {ag[q]:+.2f}" for q in oth)+f"; dropped: {drop}; two most agreeing: {top2}",flush=True)
    SETS=[("start",zero)]+[(f"mean of the other five regions' tracing updates, length {s}",vec2d(unit(mean_o)*s)) for s in (0.3,0.6,1.0)]+[("agreement-weighted mean, length 0.6",vec2d(unit(wmean)*0.6)),("mean without the least agreeing region, length 0.6",vec2d(unit(mean_d)*0.6)),("mean of the two most agreeing regions, length 0.6",vec2d(unit(mean_t)*0.6))]
    ct,C,crops=crop_for(r,2); cps=[np.ascontiguousarray(ct[y:y+1024,x:x+1024]) for _,y,x in crops]; fs=[scorer(ct,C,y,x) for _,y,x in crops]; b=None
    for nme,d in SETS:
        set_delta(tp,base,d); sc=[f(crop_map(m,c)) for f,c in zip(fs,cps)]; a_=float(np.mean([s[0] for s in sc])); wv=float(np.mean([s[1] for s in sc])); b=a_ if b is None else b
        print(f"  {nme:66s} agreement {a_:.3f} ({a_-b:+.3f})  weave-copy {wv:.3f}   [{time.time()-t0:.0f}s]",flush=True)
