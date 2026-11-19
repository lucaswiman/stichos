"""CPU check: the fix that real letters give lives in the depth-fusion layer. Does it move Scroll 1's depth-fusion OUTPUT statistics toward those the rest of the
network was trained on (the other scrolls under the starting weights)? If so, matching those statistics is a label-free objective for the same fix."""
import sys; sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"); sys.path.insert(0,"/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from cpu_lib import *
import dense_lib as DL, scipy.linalg
torch.set_num_threads(4)
m,tp,base=load(); names=[n for n,_ in tp]; zero={n:torch.zeros_like(base[n]) for n in names}
def sd_delta(path): sd=torch.load(path,map_location="cpu"); return {n:sd[n].float()-base[n] for n in names}
def A2(r): return f"{S}/A2" if r=="r1" else f"{S}/A2_{r}"
def only_df(d): return {n:(v if n.startswith("depth_fusion") else torch.zeros_like(v)) for n,v in d.items()}
rng=np.random.default_rng(0)
def s1_tiles(r,n):
    ct=np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy",mmap_mode="r"); out=[]
    while len(out)<n:
        y,x=int(rng.integers(0,3072-128)),int(rng.integers(0,3072-128)); c=np.asarray(ct[y:y+128,x:x+128])
        if (c.max(-1)>0).mean()>0.99: out.append(c[:,:,FWD])
    return torch.from_numpy(np.stack(out)).permute(0,3,1,2).float()[:,None]
meta=json.load(open(f"{R}/outputs/scoring_eval/L3/cache/meta.json")); key=lambda q: '0814' if '814' in q else '0841' if '841' in q else '0009B'; cts=np.load(f"{R}/outputs/scoring_eval/L3/cache/ct.npy",mmap_mode="r")
def src_tiles(sc,n):
    idx=[i for i in range(len(meta)) if key(meta[i][0])==sc]; out=[]
    for i in rng.permutation(idx)[:n]:
        y,x=int(rng.integers(0,385)),int(rng.integers(0,385)); out.append(np.asarray(cts[i,y:y+128,x:x+128])[:,:,FWD])
    return torch.from_numpy(np.stack(out)).permute(0,3,1,2).float()[:,None]
@torch.no_grad()
def stats(x):
    f=m.depth_fusion(teacher_model.robust_mad(x))            # [N,32,128,128]
    v=f.permute(1,0,2,3).reshape(32,-1)[:, ::7].double(); mu=v.mean(1); C=torch.cov(v); 
    # spatial roughness per channel: share of variance above ~4 px period (difference of the map from its 4 px box blur)
    lp=torch.nn.functional.avg_pool2d(f,4,1,2)[:,:,:128,:128]; rough=((f-lp).var((0,2,3))/f.var((0,2,3)).clamp(min=1e-9)).double()
    return mu.numpy(),C.numpy(),rough.numpy()
def fd(a,b):
    (m1,C1,_),(m2,C2,_)=a,b; cs=scipy.linalg.sqrtm(C1@C2); cs=cs.real if np.iscomplexobj(cs) else cs; return float(((m1-m2)**2).sum()+np.trace(C1+C2-2*cs))
XS={r:s1_tiles(r,48) for r in ("r2","r3","r1")}; XSRC={sc:src_tiles(sc,48) for sc in ("0814","0841","0009B")}
set_delta(tp,base,zero); REF=stats(torch.cat(list(XSRC.values()))); refs={sc:stats(x) for sc,x in XSRC.items()}
print("distance between the three other scrolls themselves under the starting weights (Frechet distance of depth-fusion output, 32 channels):", {f"{a}-{b}":round(fd(refs[a],refs[b]),2) for a in refs for b in refs if a<b}, flush=True)
SETS=[("start",zero)]
for r in ("r1","r2","r7","r3"):
    SETS+=[(f"10 traced letters fitted on {r} (depth-fusion part only)",only_df(sd_delta(f"{A2(r)}/oracle_s0_n10/step100.pt")))]
SETS+=[("r1 refreshed traces, label-free (depth-fusion part)",only_df(sd_delta(f"{A2('r1')}/ls_s0_online_foldA/step100.pt"))),("LetterSeg-gradient collapse r2 (depth-fusion part)",only_df(sd_delta(f"{A2('r2')}/ls_s0_grad_foldA/step100.pt"))),("LetterSeg-gradient collapse r1 (depth-fusion part)",only_df(sd_delta(f"{A2('r1')}/ls_s0_grad_foldA/step100.pt"))),
       ("Idea 5 collapse r2 (depth-fusion part)",only_df(sd_delta(f"{A2('r2')}/i5_s0/step100.pt"))),("r3 own refreshed traces, harmful (depth-fusion part)",only_df(sd_delta(f"{A2('r3')}/ls_s0_online_foldB/step100.pt")))]
print("\nScroll 1 tiles: distance of the depth-fusion output from what the rest of the network was trained on (other scrolls, starting weights); lower = more familiar input for the frozen layers")
for nm,d in SETS:
    set_delta(tp,base,d); ds=[fd(stats(XS[r]),REF) for r in XS]; rg=[float(np.abs(stats(XS[r])[2]-REF[2]).mean()) for r in XS]
    print(f"  {nm:62s} " + "  ".join(f"{r} {v:7.2f}" for r,v in zip(XS,ds)) + "   | roughness gap " + " ".join(f"{v:.3f}" for v in rg), flush=True)
