"""CPU checks: (1) do label-free tracing weights fitted on a readable region (r1, r2, r7) fix the regions where tracing fails in place (r3, r4, r6)?
(2) which parameter groups carry the benefit of labels and which the collapse?"""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, os, weave_copy as WC, dense_lib as DL
torch.set_num_threads(6); OUTD="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
m,tp,base=load(); names=[n for n,_ in tp]; zero={n:torch.zeros_like(base[n]) for n in names}
def sd_delta(path): sd=torch.load(path,map_location="cpu"); return {n:sd[n].float()-base[n] for n in names}
def A2(r): return f"{S}/A2" if r=="r1" else f"{S}/A2_{r}"
def crop_for(r, n=2):
    ct=np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy",mmap_mode="r"); C=DL.canon(r)
    c=sorted(((float((C[y:y+1024,x:x+1024]>0.5).mean()),y,x) for y in range(0,2049,512) for x in range(0,2049,512) if (np.asarray(ct[y:y+1024:16,x:x+1024:16]).max(-1)>0).mean()>0.99), reverse=True)
    out=[]; 
    for f,y,x in c:
        if all(abs(y-yy)>=1024 or abs(x-xx)>=1024 for _,yy,xx in out): out.append((f,y,x))
        if len(out)==n: break
    return ct,C,out
def scorer(ct,C,y0,x0):
    Cb=cv2.GaussianBlur(C[y0:y0+1024,x0:x0+1024],(0,0),10); W=WC.weave_images(np.ascontiguousarray(ct[y0:y0+1024,x0:x0+1024]))
    def f(P):
        Pb=cv2.GaussianBlur(P,(0,0),10); return float(np.mean([np.corrcoef(Pb[i:i+512,j:j+512].ravel()[::7],Cb[i:i+512,j:j+512].ravel()[::7])[0,1] for i in (0,512) for j in (0,512)])), WC.index(P,W)[0]
    return f
res={}; t0=time.time()
W8=[("start",zero),("r1: 3 hand-labelled letters (known to transfer)",sd_delta(f"{A2('r1')}/oracle_s0/step100.pt")),
    ("r1: refreshed LetterSeg traces, seed 0 (label-free)",sd_delta(f"{A2('r1')}/ls_s0_online_foldA/step100.pt")),("r1: refreshed traces, seed 1",sd_delta(f"{A2('r1')}/ls_s1_online_foldA/step100.pt")),("r1: refreshed traces, seed 2",sd_delta(f"{A2('r1')}/ls_s2_online_foldA/step100.pt")),
    ("r1: three rounds of static traces (label-free)",sd_delta(f"{A2('r1')}/oracle_s0_loop3_foldA/step100.pt")),("r2: one round of static traces, seed 2 (label-free)",sd_delta(f"{A2('r2')}/oracle_s2_loop1_foldA/step100.pt")),
    ("r7: refreshed traces, seed 0 (label-free)",sd_delta(f"{A2('r7')}/ls_s0_online_foldA/step100.pt"))]
for r in ("r3","r4","r6"):
    ct,C,crops=crop_for(r,2); own=[("own region: one round of static traces (fold B)",sd_delta(f"{A2(r)}/oracle_s0_loop1_foldB/step100.pt")),("own region: refreshed traces (fold B)",sd_delta(f"{A2(r)}/ls_s0_online_foldB/step100.pt"))]
    cps=[np.ascontiguousarray(ct[y:y+1024,x:x+1024]) for _,y,x in crops]; fs=[scorer(ct,C,y,x) for _,y,x in crops]
    print(f"\n== {r}: crops {[(y,x,round(f,2)) for f,y,x in crops]} (y, x, ink share of the standard map)",flush=True); b=None
    for nm,d in W8+own:
        set_delta(tp,base,d); sc=[f(crop_map(m,c)) for f,c in zip(fs,cps)]; ag=float(np.mean([s[0] for s in sc])); wv=float(np.mean([s[1] for s in sc]))
        if b is None: b=ag
        res[f"{r}|{nm}"]=dict(agree=ag,weave=wv); print(f"  {nm:58s} agreement {ag:.3f} ({ag-b:+.3f})  weave-copy {wv:.3f}   [{time.time()-t0:.0f}s]",flush=True)
    json.dump(res,open(f"{OUTD}/m5_res.json","w"),indent=1)
# (2) group ablation on r2
def only(d,pred): return {n:(v if pred(n) else torch.zeros_like(v)) for n,v in d.items()}
G=[("depth fusion only (7,425 weights)",lambda n:n.startswith("depth_fusion")),("encoder norms only (26,048)",lambda n:"shared_encoder" in n),("decoder norms only (1,600)",lambda n:"shared_decoder" in n),("norm gains only",lambda n:n.endswith("norm.weight")),("norm offsets only",lambda n:n.endswith("norm.bias"))]
for r in ("r2",):
    ct,C,crops=crop_for(r,2); cps=[np.ascontiguousarray(ct[y:y+1024,x:x+1024]) for _,y,x in crops]; fs=[scorer(ct,C,y,x) for _,y,x in crops]
    dl=sd_delta(f"{A2(r)}/oracle_s0_n10/step100.pt"); dc=sd_delta(f"{A2(r)}/ls_s0_grad_foldA/step100.pt")
    print(f"\n== {r} group ablation: crops {[(y,x,round(f,2)) for f,y,x in crops]}",flush=True); b=None
    for nm,d in [("start",zero),("10 traced letters: all weights",dl)]+[("10 traced letters: "+g,only(dl,p)) for g,p in G]+[("LetterSeg-gradient collapse: all weights",dc)]+[("collapse: "+g,only(dc,p)) for g,p in G]:
        set_delta(tp,base,d); sc=[f(crop_map(m,c)) for f,c in zip(fs,cps)]; ag=float(np.mean([s[0] for s in sc])); wv=float(np.mean([s[1] for s in sc]))
        if b is None: b=ag
        res[f"abl|{nm}"]=dict(agree=ag,weave=wv); print(f"  {nm:58s} agreement {ag:.3f} ({ag-b:+.3f})  weave-copy {wv:.3f}   [{time.time()-t0:.0f}s]",flush=True)
    json.dump(res,open(f"{OUTD}/m5_res.json","w"),indent=1)
