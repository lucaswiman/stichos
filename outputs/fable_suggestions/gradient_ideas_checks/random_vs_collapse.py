"""CPU check: (A) is the mesh a property of the DIRECTION of the collapsed update or of any update of that size? (random / shuffled controls on Scroll 1 crops)
(B) do Scroll-1 collapse weights also wreck the model's maps of the labelled source scrolls (does a source-scroll anchor have teeth)?"""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import cv2, os, weave_copy as WC, dense_lib as DL
from sklearn.metrics import average_precision_score
torch.set_num_threads(8); OUTD="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
m,tp,base=load(); names=[n for n,_ in tp]
def sd_delta(path): sd=torch.load(path,map_location="cpu"); return {n:sd[n].float()-base[n] for n in names}
def shuffled(d,seed):
    g=torch.Generator().manual_seed(seed); return {n:v.flatten()[torch.randperm(v.numel(),generator=g)].view_as(v) for n,v in d.items()}
def gauss_like(d,seed,mult=1.0):
    g=torch.Generator().manual_seed(seed); return {n:torch.randn(v.shape,generator=g)*v.pow(2).mean().sqrt()*mult for n,v in d.items()}
def scaled(d,s): return {n:v*s for n,v in d.items()}
def A2(r): return f"{S}/A2" if r=="r1" else f"{S}/A2_{r}"
hann=np.outer(np.hanning(130)[1:-1],np.hanning(130)[1:-1]).astype(np.float32)
@torch.no_grad()
def crop_map_ov(ctpad):   # ctpad [H+128, W+128, 16] (64 px context each side) -> map of the inner [H,W], stride 64 Hann blend
    Hp,Wp=ctpad.shape[:2]; vol=torch.from_numpy(np.ascontiguousarray(ctpad[:,:,FWD])).permute(2,0,1).contiguous(); pos=[(y,x) for y in range(0,Hp-127,64) for x in range(0,Wp-127,64)]
    z=torch.sigmoid(tiles_fwd(m,vol,pos)).numpy(); acc=np.zeros((Hp,Wp),np.float32); ws=np.zeros((Hp,Wp),np.float32)
    for (y,x),zz in zip(pos,z): acc[y:y+128,x:x+128]+=zz*hann; ws[y:y+128,x:x+128]+=hann
    return (acc/np.maximum(ws,1e-6))[64:-64,64:-64]
res={}
# ---------- A: Scroll 1 crops
for r in ("r2","r7","r1"):
    ct=np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy",mmap_mode="r"); C=DL.canon(r)
    best=max(((float((C[y:y+1024,x:x+1024]>0.5).mean()),y,x) for y in range(512,1537,512) for x in range(512,1537,512) if (np.asarray(ct[y:y+1024:16,x:x+1024:16]).max(-1)>0).mean()>0.99), default=None)
    _,y0,x0=best; cpad=np.ascontiguousarray(ct[y0-64:y0+1088,x0-64:x0+1088]); Cc=C[y0:y0+1024,x0:x0+1024]; Cb=cv2.GaussianBlur(Cc,(0,0),10); W=WC.weave_images(np.ascontiguousarray(ct[y0:y0+1024,x0:x0+1024]))
    def score(P):
        Pb=cv2.GaussianBlur(P,(0,0),10); ag=np.mean([np.corrcoef(Pb[i:i+512,j:j+512].ravel()[::7],Cb[i:i+512,j:j+512].ravel()[::7])[0,1] for i in (0,512) for j in (0,512)]); return dict(agree=float(ag),weave=WC.index(P,W)[0],meanP=float(P.mean()),sdP=float(P.std()))
    dc=sd_delta(f"{A2(r)}/ls_s0_grad_foldA/step100.pt"); dl=sd_delta(f"{A2(r)}/oracle_s0_n10/step100.pt"); dt=sd_delta(f"{A2(r)}/oracle_s0_loop1_foldA/step100.pt"); di=sd_delta(f"{A2(r)}/i5_s0/step100.pt")
    sets=[("start",None),("LetterSeg-gradient run (collapsed)",dc),("  same, entries shuffled within each tensor, seed 0",shuffled(dc,0)),("  same, shuffled, seed 1",shuffled(dc,1)),("  Gaussian noise of the same per-tensor size, seed 0",gauss_like(dc,0)),("  Gaussian noise, seed 1",gauss_like(dc,1)),
          ("  collapsed update x 0.5",scaled(dc,0.5)),("  collapsed update x 0.25",scaled(dc,0.25)),("  Gaussian noise x 2",gauss_like(dc,2,2.0)),
          ("Idea 5 gradient run, no anchor",di),("  same, shuffled",shuffled(di,0)),("10 traced letters",dl),("  same, shuffled",shuffled(dl,0)),("LetterSeg traces as labels (round 1)",dt),("  same, shuffled",shuffled(dt,0))]
    print(f"\n== Scroll 1 {r}, crop y0={y0} x0={x0} (ink share of the standard map {best[0]:.2f})",flush=True)
    for nm,d in sets:
        set_delta(tp,base,d if d is not None else {n:torch.zeros_like(base[n]) for n in names}); P=crop_map_ov(cpad); s=score(P); s["norm"]=float(np.sqrt(sum(float(v.pow(2).sum()) for v in d.values()))) if d else 0.0
        res[f"{r}|{nm}"]=s; print(f"  {nm:58s} |delta| {s['norm']:.2f}  agreement {s['agree']:+.3f}  weave-copy {s['weave']:.3f}  mean ink {s['meanP']:.3f} sd {s['sdP']:.3f}",flush=True)
        if nm in ("start","LetterSeg-gradient run (collapsed)","  same, entries shuffled within each tensor, seed 0","10 traced letters"): np.save(f"{OUTD}/m2_{r}_{len([k for k in res if k.startswith(r)])}.npy",P.astype(np.float16))
    json.dump(res,open(f"{OUTD}/m2_res.json","w"),indent=1)
# ---------- B: source scrolls
meta=json.load(open(f"{R}/outputs/scoring_eval/L3/cache/meta.json")); key=lambda q: '0814' if '814' in q else '0841' if '841' in q else '0009B'
lab=np.load(f"{R}/outputs/scoring_eval/L3/cache/lab.npy",mmap_mode="r"); cts=np.load(f"{R}/outputs/scoring_eval/L3/cache/ct.npy",mmap_mode="r")
rng=np.random.default_rng(0); sel=[]
for sc in ("0814","0841","0009B"):
    idx=[i for i in range(len(meta)) if key(meta[i][0])==sc]; idx=rng.permutation(idx)[:60]
    good=[i for i in idx if (np.asarray(lab[i])==2).mean()>0.02 and (np.asarray(lab[i])==1).mean()>0.02][:8]; sel+=good; print(sc,"tiles",good,flush=True)
SCT=[np.ascontiguousarray(cts[i]) for i in sel]; SLB=[np.asarray(lab[i]) for i in sel]; SW=[WC.weave_images(c) for c in SCT]; skey=[key(meta[i][0]) for i in sel]
def src_eval():
    Ps=[crop_map(m,c) for c in SCT]; y=np.concatenate([(l[l>0]==2) for l in SLB]); p=np.concatenate([P[l>0] for P,l in zip(Ps,SLB)])
    out=dict(AP=float(average_precision_score(y,p)),weave=float(np.mean([WC.index(P,W)[0] for P,W in zip(Ps,SW)])),meanP=float(np.mean([P.mean() for P in Ps])))
    for sc in ("0814","0841","0009B"):
        ii=[k for k in range(len(sel)) if skey[k]==sc]; y_=np.concatenate([(SLB[k][SLB[k]>0]==2) for k in ii]); p_=np.concatenate([Ps[k][SLB[k]>0] for k in ii]); out["AP_"+sc]=float(average_precision_score(y_,p_))
    # ink loss as in training (BCE + dice on labelled pixels), per tile
    ls=[]
    for P,l in zip(Ps,SLB):
        mk=l>0; t=(l==2)[mk].astype(np.float32); q=np.clip(P[mk],1e-6,1-1e-6); bce=-(t*np.log(q)+(1-t)*np.log(1-q)).mean(); dice=1-(2*(q*t).sum()+1)/(q.sum()+t.sum()+1); ls.append(0.5*(bce+dice))
    out["loss"]=float(np.mean(ls)); return out,Ps
set_delta(tp,base,{n:torch.zeros_like(base[n]) for n in names}); b0,P0s=src_eval(); print("\n== source scrolls (%d labelled tiles): start %s"%(len(sel),json.dumps({k:round(v,3) for k,v in b0.items()})),flush=True); res["src|start"]=b0
SS=[]
for r in ("r1","r2","r7"):
    dc=sd_delta(f"{A2(r)}/ls_s0_grad_foldA/step100.pt"); SS+=[(f"LetterSeg-gradient collapse fitted on {r}",dc),(f"  shuffled within tensors ({r})",shuffled(dc,0)),(f"Idea 5 gradient, no anchor, fitted on {r}",sd_delta(f"{A2(r)}/i5_s0/step100.pt")),(f"10 traced letters on {r}",sd_delta(f"{A2(r)}/oracle_s0_n10/step100.pt")),(f"whole half traced on {r}",sd_delta(f"{A2(r)}/oracle_s0_nall/step100.pt")),(f"LetterSeg traces as labels on {r}",sd_delta(f"{A2(r)}/oracle_s0_loop1_foldA/step100.pt"))]
for r in ("r3","r4"):
    SS+=[(f"Idea 5 gradient, no anchor, fitted on {r}",sd_delta(f"{A2(r)}/i5_s0/step100.pt")),(f"10 traced letters on {r}",sd_delta(f"{A2(r)}/oracle_s0_n10/step100.pt"))]
for nm,d in SS:
    set_delta(tp,base,d); o,Ps=src_eval(); o["corr_with_start"]=float(np.mean([np.corrcoef(a.ravel()[::5],b.ravel()[::5])[0,1] for a,b in zip(Ps,P0s)])); res["src|"+nm]=o
    print(f"  {nm:48s} label AP {o['AP']:.3f} ({o['AP']-b0['AP']:+.3f}; per scroll {o['AP_0814']-b0['AP_0814']:+.2f} {o['AP_0841']-b0['AP_0841']:+.2f} {o['AP_0009B']-b0['AP_0009B']:+.2f})  ink loss {o['loss']:.3f} ({o['loss']-b0['loss']:+.3f})  weave-copy {o['weave']:.3f} ({o['weave']-b0['weave']:+.3f})  corr with start map {o['corr_with_start']:.2f}  mean ink {o['meanP']:.2f}",flush=True)
    json.dump(res,open(f"{OUTD}/m2_res.json","w"),indent=1)
