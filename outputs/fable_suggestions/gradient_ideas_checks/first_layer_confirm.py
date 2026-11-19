"""CPU check: confirm on other weights that everything lives in the depth-fusion layer."""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, os, weave_copy as WC, dense_lib as DL
torch.set_num_threads(4)
m,tp,base=load(); names=[n for n,_ in tp]; zero={n:torch.zeros_like(base[n]) for n in names}
def sd_delta(path): sd=torch.load(path,map_location="cpu"); return {n:sd[n].float()-base[n] for n in names}
def A2(r): return f"{S}/A2" if r=="r1" else f"{S}/A2_{r}"
def only(d,pred): return {n:(v if pred(n) else torch.zeros_like(v)) for n,v in d.items()}
DFp=lambda n:n.startswith("depth_fusion"); NOT=lambda n:not n.startswith("depth_fusion")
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
def run(r,SETS):
    ct,C,crops=crop_for(r,2); cps=[np.ascontiguousarray(ct[y:y+1024,x:x+1024]) for _,y,x in crops]; fs=[scorer(ct,C,y,x) for _,y,x in crops]; b=None; print(f"\n== {r}",flush=True)
    for nm,d in SETS:
        set_delta(tp,base,d); sc=[f(crop_map(m,c)) for f,c in zip(fs,cps)]; ag=float(np.mean([s[0] for s in sc])); wv=float(np.mean([s[1] for s in sc])); b=ag if b is None else b
        print(f"  {nm:74s} agreement {ag:.3f} ({ag-b:+.3f})  weave-copy {wv:.3f}   [{time.time()-t0:.0f}s]",flush=True)
t1=sd_delta(f"{A2('r1')}/ls_s0_online_foldA/step100.pt"); h1=sd_delta(f"{A2('r1')}/oracle_s0/step100.pt"); i2=sd_delta(f"{A2('r2')}/i5_s0/step100.pt"); c7=sd_delta(f"{A2('r7')}/ls_s0_grad_foldA/step100.pt")
run("r4",[("start",zero),("r1 refreshed traces: depth-fusion layer only",only(t1,DFp)),("r1 refreshed traces: everything except the depth-fusion layer",only(t1,NOT)),("r1 three hand-labelled letters: depth-fusion layer only",only(h1,DFp)),("r1 three hand-labelled letters: everything except it",only(h1,NOT))])
run("r2",[("start",zero),("Idea 5 gradient collapse (r2): all weights",i2),("Idea 5 gradient collapse: depth-fusion layer only",only(i2,DFp)),("Idea 5 gradient collapse: everything except it",only(i2,NOT))])
run("r7",[("start",zero),("LetterSeg-gradient collapse (r7): depth-fusion layer only",only(c7,DFp)),("LetterSeg-gradient collapse (r7): everything except it",only(c7,NOT))])
