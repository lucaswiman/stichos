"""CPU check: averaging independently fitted updates across regions (the true fix is the same everywhere; mistakes differ). Evaluated on crops of r3 and r4."""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, os, weave_copy as WC, dense_lib as DL
torch.set_num_threads(6)
m,tp,base=load(); names=[n for n,_ in tp]; zero={n:torch.zeros_like(base[n]) for n in names}
def sd_delta(path): sd=torch.load(path,map_location="cpu"); return {n:sd[n].float()-base[n] for n in names}
def A2(r): return f"{S}/A2" if r=="r1" else f"{S}/A2_{r}"
def mean(ds): return {n:torch.stack([d[n] for d in ds]).mean(0) for n in names}
def masked_mean(ds,k):
    out={}
    for n in names:
        st=torch.stack([d[n] for d in ds]); s=torch.sign(st).sum(0).abs(); out[n]=st.mean(0)*(s>=2*k-len(ds)).float()
    return out
def crop_for(r, n=2):
    ct=np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy",mmap_mode="r"); C=DL.canon(r)
    c=sorted(((float((C[y:y+1024,x:x+1024]>0.5).mean()),y,x) for y in range(0,2049,512) for x in range(0,2049,512) if (np.asarray(ct[y:y+1024:16,x:x+1024:16]).max(-1)>0).mean()>0.99), reverse=True); out=[]
    for f,y,x in c:
        if all(abs(y-yy)>=1024 or abs(x-xx)>=1024 for _,yy,xx in out): out.append((f,y,x))
        if len(out)==n: break
    return ct,C,out
def scorer(ct,C,y0,x0):
    Cb=cv2.GaussianBlur(C[y0:y0+1024,x0:x0+1024],(0,0),10); W=WC.weave_images(np.ascontiguousarray(ct[y0:y0+1024,x0:x0+1024]))
    def f(P):
        Pb=cv2.GaussianBlur(P,(0,0),10); return float(np.mean([np.corrcoef(Pb[i:i+512,j:j+512].ravel()[::7],Cb[i:i+512,j:j+512].ravel()[::7])[0,1] for i in (0,512) for j in (0,512)])), WC.index(P,W)[0]
    return f
fold=dict(r1="foldA",r2="foldA",r7="foldA",r3="foldB",r4="foldB",r6="foldB"); R6=["r1","r2","r3","r4","r6","r7"]
st={r:sd_delta(f"{A2(r)}/oracle_s0_loop1_{fold[r]}/step100.pt") for r in R6}; on={r:sd_delta(f"{A2(r)}/ls_s0_online_{fold[r]}/step100.pt") for r in R6}
i5={r:sd_delta(f"{A2(r)}/i5_s0/step100.pt") for r in ["r1","r2","r3","r4","r5","r6","r7"]}; lg={r:sd_delta(f"{A2(r)}/ls_s0_grad_foldA/step100.pt") for r in ["r1","r2","r7"]}
t0=time.time()
for r in ("r3","r4"):
    ct,C,crops=crop_for(r,2); cps=[np.ascontiguousarray(ct[y:y+1024,x:x+1024]) for _,y,x in crops]; fs=[scorer(ct,C,y,x) for _,y,x in crops]; oth=[q for q in R6 if q!=r]
    SETS=[("start",zero),("mean of static-trace updates fitted in all six regions (label-free)",mean([st[q] for q in R6])),("  the same without this region's own",mean([st[q] for q in oth])),
          ("mean of refreshed-trace updates, all six regions",mean([on[q] for q in R6])),("  the same without this region's own",mean([on[q] for q in oth])),
          ("  static, all six, only weights where >= 5 of 6 agree in sign",masked_mean([st[q] for q in R6],5)),
          ("mean of Idea 5 gradient updates (no anchor), seven regions",mean(list(i5.values()))),("mean of LetterSeg-gradient updates, three regions",mean(list(lg.values())))]
    print(f"\n== {r}",flush=True); b=None
    for nm,d in SETS:
        set_delta(tp,base,d); sc=[f(crop_map(m,c)) for f,c in zip(fs,cps)]; ag=float(np.mean([s[0] for s in sc])); wv=float(np.mean([s[1] for s in sc])); b=ag if b is None else b
        print(f"  {nm:70s} |delta| {float(np.sqrt(sum(float(v.pow(2).sum()) for v in d.values()))):.2f}  agreement {ag:.3f} ({ag-b:+.3f})  weave-copy {wv:.3f}   [{time.time()-t0:.0f}s]",flush=True)
