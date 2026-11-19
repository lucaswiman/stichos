"""CPU check: apply the AVERAGE of many independent handwriting-gradient runs (depth-fusion part only). If the fix is one direction shared by the scan
and the mesh is different in every run, the average should help even where every single run collapses. Evaluated on crops of regions 3 and 4 (never used for these runs)."""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, os, re, weave_copy as WC, dense_lib as DL
torch.set_num_threads(4); out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
m,tp,base=load(); names=[n for n,_ in tp]; zero={n:torch.zeros_like(base[n]) for n in names}
J=json.load(open(f"{out}/deltas.json")); keys=J["keys"]; sizes=J["sizes"]; off=np.cumsum([0]+sizes); dfmask=np.zeros(off[-1],bool)
for i,k in enumerate(keys):
    if k.startswith("depth_fusion"): dfmask[off[i]:off[i+1]]=True
def vec2d(v): return {k:torch.from_numpy(v[off[i]:off[i+1]].astype(np.float32)).view_as(base[k]) for i,k in enumerate(keys)}
X1=np.load(f"{out}/deltas.npy")*dfmask[None]; rows1=J["rows"]; X2=np.load(f"{out}/deltas2.npy")*dfmask[None]; rows2=json.load(open(f"{out}/deltas2.json")); K2=np.array([r["kind"] for r in rows2])
def fam(n):
    if n.startswith("i5_null"): return "null"
    if n.startswith("i5") and ("cons" in n): return "i5+anchor"
    if n.startswith("i5"): return "i5"
    return "other"
F1=np.array([fam(r["run"]) for r in rows1]); st=np.array([r["step"] for r in rows1]); rg=np.array([r["reg"] for r in rows1]); dag1=np.array([r["dag"] for r in rows1])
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
def U(v,s): return vec2d(v/np.linalg.norm(v)*s)
sel=lambda A,s: (F1=="i5")&(st==s)&(rg==A)
m_r1_10=X1[sel("A2",10)].mean(0); m_r2_10=X1[sel("A2_r2",10)].mean(0); m_r2_100=X1[sel("A2_r2",100)].mean(0); m_r1_100=X1[sel("A2",100)].mean(0)
print("runs averaged: Idea 5 gradient without anchor (all variants): region 1 step 10 n=%d, region 2 step 10 n=%d (of which collapsed by step 100: %d of %d), region 2 step 100 n=%d"%(sel("A2",10).sum(),sel("A2_r2",10).sum(),(dag1[sel("A2_r2",100)]<-0.10).sum(),sel("A2_r2",100).sum(),sel("A2_r2",100).sum()))
print("length of the plain mean update inside the layer: r1 step 10 %.2f, r2 step 10 %.2f, r2 step 100 %.2f (single run at step 100: about 0.8)"%(np.linalg.norm(m_r1_10),np.linalg.norm(m_r2_10),np.linalg.norm(m_r2_100)),flush=True)
lg=X2[K2=="lsgrad"].mean(0); i5own=X2[K2=="i5"].mean(0); one_r2=X1[np.where(sel("A2_r2",100))[0][0]]
SETS=[("start",zero),
 ("mean of region-2 Idea 5 runs at step 100 (each collapses alone), as is",vec2d(m_r2_100)),("  same direction, length 0.3",U(m_r2_100,0.3)),("  same direction, length 0.6",U(m_r2_100,0.6)),
 ("mean of region-2 Idea 5 runs at step 10, length 0.3",U(m_r2_10,0.3)),("mean of region-1 Idea 5 runs at step 100, length 0.3",U(m_r1_100,0.3)),("  same, length 0.6",U(m_r1_100,0.6)),
 ("mean of 7 Idea 5 runs, one per region 1-7 (step 100), length 0.3",U(i5own,0.3)),
 ("mean of 18 LetterSeg-gradient runs (regions 1, 2, 7), length 0.3",U(lg,0.3)),("  same, length 0.6",U(lg,0.6)),
 ("one single region-2 Idea 5 run (step 100), as is, for comparison",vec2d(one_r2))]
t0=time.time()
for r in ("r3","r4"):
    ct,C,crops=crop_for(r,2); cps=[np.ascontiguousarray(ct[y:y+1024,x:x+1024]) for _,y,x in crops]; fs=[scorer(ct,C,y,x) for _,y,x in crops]; b=None; print(f"\n== {r}",flush=True)
    for nm,d in SETS:
        set_delta(tp,base,d); sc=[f(crop_map(m,c)) for f,c in zip(fs,cps)]; ag=float(np.mean([s[0] for s in sc])); wv=float(np.mean([s[1] for s in sc])); b=ag if b is None else b
        print(f"  {nm:74s} |update| {float(np.sqrt(sum(float(v.pow(2).sum()) for v in d.values()))):.2f}  agreement {ag:.3f} ({ag-b:+.3f})  weave-copy {wv:.3f}   [{time.time()-t0:.0f}s]",flush=True)
