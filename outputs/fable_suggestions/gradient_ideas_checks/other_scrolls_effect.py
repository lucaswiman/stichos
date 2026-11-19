"""CPU check B: do weights that collapsed on Scroll 1 also wreck the weak model's maps of the labelled source scrolls? (does a source anchor have teeth?)
and do weights fitted to real Scroll 1 letters keep the source scrolls intact (is there a joint solution with shared weights?)"""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, os, weave_copy as WC
from sklearn.metrics import average_precision_score
torch.set_num_threads(6); OUTD="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
m,tp,base=load(); names=[n for n,_ in tp]
def sd_delta(path): sd=torch.load(path,map_location="cpu"); return {n:sd[n].float()-base[n] for n in names}
def shuffled(d,seed):
    g=torch.Generator().manual_seed(seed); return {n:v.flatten()[torch.randperm(v.numel(),generator=g)].view_as(v) for n,v in d.items()}
def A2(r): return f"{S}/A2" if r=="r1" else f"{S}/A2_{r}"
meta=json.load(open(f"{R}/outputs/scoring_eval/L3/cache/meta.json")); key=lambda q: '0814' if '814' in q else '0841' if '841' in q else '0009B'
lab=np.load(f"{R}/outputs/scoring_eval/L3/cache/lab.npy",mmap_mode="r"); cts=np.load(f"{R}/outputs/scoring_eval/L3/cache/ct.npy",mmap_mode="r")
rng=np.random.default_rng(0); sel=[]
for sc in ("0814","0841","0009B"):
    idx=[i for i in range(len(meta)) if key(meta[i][0])==sc]; idx=rng.permutation(idx)[:80]
    good=[int(i) for i in idx if (np.asarray(lab[i])==2).mean()>0.02 and (np.asarray(lab[i])==1).mean()>0.02][:6]; sel+=good; print(sc,"tiles",good,flush=True)
SCT=[np.ascontiguousarray(cts[i]) for i in sel]; SLB=[np.asarray(lab[i]) for i in sel]; SW=[WC.weave_images(c) for c in SCT]; skey=[key(meta[i][0]) for i in sel]
def src_eval():
    Ps=[crop_map(m,c) for c in SCT]; y=np.concatenate([(l[l>0]==2) for l in SLB]); p=np.concatenate([P[l>0] for P,l in zip(Ps,SLB)])
    out=dict(AP=float(average_precision_score(y,p)),weave=float(np.mean([WC.index(P,W)[0] for P,W in zip(Ps,SW)])),meanP=float(np.mean([P.mean() for P in Ps])))
    for sc in ("0814","0841","0009B"):
        ii=[k for k in range(len(sel)) if skey[k]==sc]; y_=np.concatenate([(SLB[k][SLB[k]>0]==2) for k in ii]); p_=np.concatenate([Ps[k][SLB[k]>0] for k in ii]); out["AP_"+sc]=float(average_precision_score(y_,p_))
    ls=[]
    for P,l in zip(Ps,SLB):
        mk=l>0; t=(l==2)[mk].astype(np.float32); q=np.clip(P[mk],1e-6,1-1e-6); bce=-(t*np.log(q)+(1-t)*np.log(1-q)).mean(); dice=1-(2*(q*t).sum()+1)/(q.sum()+t.sum()+1); ls.append(0.5*(bce+dice))
    out["loss"]=float(np.mean(ls)); return out,Ps
res={}; t0=time.time()
set_delta(tp,base,{n:torch.zeros_like(base[n]) for n in names}); b0,P0s=src_eval(); print("\n== source scrolls (%d labelled tiles): start %s  (%.0fs)"%(len(sel),json.dumps({k:round(v,3) for k,v in b0.items()}),time.time()-t0),flush=True); res["start"]=b0
SS=[("LetterSeg-gradient collapse fitted on r2",sd_delta(f"{A2('r2')}/ls_s0_grad_foldA/step100.pt")),("10 traced letters on r2",sd_delta(f"{A2('r2')}/oracle_s0_n10/step100.pt")),
    ("LetterSeg-gradient collapse fitted on r1",sd_delta(f"{A2('r1')}/ls_s0_grad_foldA/step100.pt")),("10 traced letters on r1",sd_delta(f"{A2('r1')}/oracle_s0_n10/step100.pt")),
    ("Idea 5 gradient, no anchor, fitted on r2",sd_delta(f"{A2('r2')}/i5_s0/step100.pt")),("  LetterSeg collapse r2, shuffled within tensors",shuffled(sd_delta(f"{A2('r2')}/ls_s0_grad_foldA/step100.pt"),0)),
    ("LetterSeg-gradient collapse fitted on r7",sd_delta(f"{A2('r7')}/ls_s0_grad_foldA/step100.pt")),("whole half traced on r7",sd_delta(f"{A2('r7')}/oracle_s0_nall/step100.pt")),
    ("LetterSeg traces as labels on r1",sd_delta(f"{A2('r1')}/oracle_s0_loop1_foldA/step100.pt")),("Idea 5 gradient, no anchor, fitted on r3",sd_delta(f"{A2('r3')}/i5_s0/step100.pt")),("3 hand-labelled letters on r1 (oracle_s0)",sd_delta(f"{A2('r1')}/oracle_s0/step100.pt"))]
for nm,d in SS:
    set_delta(tp,base,d); o,Ps=src_eval(); o["corr_with_start"]=float(np.mean([np.corrcoef(a.ravel()[::5],b.ravel()[::5])[0,1] for a,b in zip(Ps,P0s)])); res[nm]=o
    print(f"  {nm:48s} label AP {o['AP']:.3f} ({o['AP']-b0['AP']:+.3f}; per scroll {o['AP_0814']-b0['AP_0814']:+.2f} {o['AP_0841']-b0['AP_0841']:+.2f} {o['AP_0009B']-b0['AP_0009B']:+.2f})  ink loss {o['loss']:.3f} ({o['loss']-b0['loss']:+.3f})  weave-copy {o['weave']:.3f} ({o['weave']-b0['weave']:+.3f})  corr with start map {o['corr_with_start']:.2f}  mean ink {o['meanP']:.2f}  ({time.time()-t0:.0f}s)",flush=True)
    json.dump(res,open(f"{OUTD}/m2b_res.json","w"),indent=1)
