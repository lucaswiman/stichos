"""Inside the depth-fusion layer: does the AVERAGE update of each label-free family point along the label direction (the one direction that fixes the scan)?"""
import json, numpy as np, re
out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
J=json.load(open(f"{out}/deltas.json")); keys=J["keys"]; sizes=J["sizes"]; off=np.cumsum([0]+sizes); df=np.concatenate([np.arange(off[i],off[i+1]) for i,k in enumerate(keys) if k.startswith("depth_fusion")])
X2=np.load(f"{out}/deltas2.npy")[:,df]; rows2=json.load(open(f"{out}/deltas2.json")); K=np.array([r["kind"] for r in rows2]); reg2=np.array([r["reg"] for r in rows2]); dag2=np.array([r["dag"] for r in rows2])
uL_all=X2[K=="labels"].mean(0); 
def unit(v): return v/np.linalg.norm(v)
def cosmean(M,exclude_regs=None):
    return float(unit(M.mean(0))@unit(uL_all))
rng=np.random.default_rng(0)
def floor(n,typ):   # cosine of the mean of n unrelated updates with the label direction: about 1/sqrt(dim) scale; estimate by random directions
    return float(np.std([unit(rng.standard_normal((n,len(df))).mean(0))@unit(uL_all) for _ in range(200)]))
print("label direction = mean of 46 label-fitted updates (7 regions), depth-fusion weights. Noise floor for an unrelated mean: about %.3f"%floor(10,1))
print("\nstep-100 updates, runs scored on whole regions (regions 1-7):")
for k in ("traces","traces_online","confirm","pseudo","xs","i5+anchor","i5","lsgrad"):
    m=K==k; cs=[float(unit(x)@unit(uL_all)) for x in X2[m]]
    # leave-region-out label direction to avoid any leakage is unnecessary here (label runs are other runs), but report per-run mean too
    print(f"  {k:14s} n={m.sum():3d}  cosine of the family's MEAN update with the label direction {cosmean(X2[m]):+.3f}   (single runs: mean {np.mean(cs):+.3f}, min {np.min(cs):+.3f}, max {np.max(cs):+.3f}); share of runs with positive cosine {np.mean(np.array(cs)>0):.2f}")
m=dag2<-0.10; print(f"  all collapsed runs  n={m.sum():3d}  mean-update cosine {cosmean(X2[m]):+.3f}; single runs mean {np.mean([unit(x)@unit(uL_all) for x in X2[m]]):+.3f}")
# does the cosine of a single run with the label direction (from OTHER regions) predict its outcome?
from scipy.stats import spearmanr
cs=[];dd=[];kk=[]
for i in range(len(X2)):
    mL=(K=="labels")&(reg2!=reg2[i]); u=unit(X2[mL].mean(0)); cs.append(float(X2[i]@u)); dd.append(dag2[i]); kk.append(K[i])
cs=np.array(cs); dd=np.array(dd); kk=np.array(kk)
print("\nprojection of each run's depth-fusion update on the label direction of OTHER regions vs its whole-region agreement change: Spearman %.2f (all %d runs)"%(spearmanr(cs,dd)[0],len(cs)))
for k in ("traces","traces_online","confirm","i5","i5+anchor","lsgrad","pseudo"):
    m=kk==k; print(f"    within {k:14s} n={m.sum():2d}: Spearman {spearmanr(cs[m],dd[m])[0]:+.2f}; mean projection {cs[m].mean():+.3f}")
# early steps of the gradient runs (regions 1 and 2, first collection)
X1=np.load(f"{out}/deltas.npy")[:,df]; rows1=J["rows"]
def fam(n):
    if n.startswith("i5_null"): return "null"
    if n.startswith("i5") and ("cons" in n): return "i5+anchor"
    if n.startswith("i5"): return "i5"
    if n.startswith("ls_") and "online" in n: return "traces_online"
    if n.startswith("ls_"): return "lsgrad"
    if n.startswith("pl_"): return "pseudo(+)"
    if n.startswith("oracle_s") and re.fullmatch(r"oracle_s\d",n): return "labels(hand)"
    return "other"
F1=np.array([fam(r["run"]) for r in rows1]); st=np.array([r["step"] for r in rows1]); rg=np.array([r["reg"] for r in rows1])
print("\nby step (regions 1 and 2, all saved checkpoints): cosine of the family's MEAN update with the label direction, and mean length of the update inside the layer")
for k in ("i5","i5+anchor","lsgrad","traces_online","pseudo(+)","null"):
    line=f"  {k:14s}"
    for s in (10,25,50,100):
        m=(F1==k)&(st==s)
        if m.sum()>=2: line+=f"  step {s}: {cosmean(X1[m]):+.3f} (n={m.sum()}, |u| {np.mean(np.linalg.norm(X1[m],axis=1)):.2f})"
    print(line)
for A in ("A2","A2_r2"):
    m=(F1=="i5")&(st==10)&(rg==A); m2=(F1=="lsgrad")&(st==10)&(rg==A)
    print(f"  {A}: i5 step 10 mean-update cosine {cosmean(X1[m]):+.3f} (n={m.sum()})" + (f"; LetterSeg gradient {cosmean(X1[m2]):+.3f} (n={m2.sum()})" if m2.sum()>=2 else ""))
