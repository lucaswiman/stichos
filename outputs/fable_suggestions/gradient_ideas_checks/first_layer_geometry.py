"""Geometry of the updates inside the depth-fusion layer only (7,425 weights), where both the benefit and the collapse live."""
import json, numpy as np
from scipy.stats import spearmanr
out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
J=json.load(open(f"{out}/deltas.json")); keys=J["keys"]; sizes=J["sizes"]; off=np.cumsum([0]+sizes)
df=np.concatenate([np.arange(off[i],off[i+1]) for i,k in enumerate(keys) if k.startswith("depth_fusion")]); print("depth-fusion weights:",len(df))
parts={k:np.arange(off[i],off[i+1]) for i,k in enumerate(keys) if k.startswith("depth_fusion")}
Xall=np.load(f"{out}/deltas2.npy"); rows=json.load(open(f"{out}/deltas2.json")); X=Xall[:,df]; K=np.array([r["kind"] for r in rows]); reg=np.array([r["reg"] for r in rows]); dag=np.array([r["dag"] for r in rows])
nrm=np.linalg.norm(X,axis=1); U=X/nrm[:,None]; bad=dag<-0.10
print("share of each family's squared update that is inside the depth-fusion layer (21% of the weights):")
for k in ("labels","traces","traces_online","pseudo","i5","i5+anchor","lsgrad","confirm"):
    m=K==k; print(f"  {k:14s} {np.mean((X[m]**2).sum(1)/(Xall[m]**2).sum(1)):.3f}   |update| inside the layer {nrm[m].mean():.2f}")
def mc(a,b):
    M=U[a]@U[b].T
    if (len(a)==len(b)) and (a==b).all(): n=a.sum(); return (M.sum()-n)/(n*(n-1))
    return M.mean()
ks=["labels","confirm","traces","traces_online","pseudo","i5","i5+anchor","lsgrad"]
print("\nmean pairwise cosine between families, depth-fusion weights only")
print(" "*14+"".join(f"{k[:11]:>12s}" for k in ks))
for a in ks: print(f"{a:14s}"+"".join(f"{mc(K==a,K==b):12.3f}" for b in ks))
print("\ncollapsed runs (n=%d): pairwise cosine %.3f; with label runs %.3f; label runs across regions %.3f"%(bad.sum(), mc(bad,bad), (U[bad]@U[K=='labels'].T).mean(), np.mean([U[i]@U[j] for i in np.where(K=='labels')[0] for j in np.where(K=='labels')[0] if i<j and reg[i]!=reg[j]])))
for nm,m in (("labels",K=="labels"),("collapsed",bad),("lsgrad",K=="lsgrad"),("i5 (no anchor)",K=="i5"),("traces(all)",np.isin(K,["traces","traces_online"]))):
    s=np.linalg.svd(U[m],full_matrices=False)[1]; e=s**2/(s**2).sum(); print(f"  {nm}: n={m.sum()}, top 1/2/3/5 directions hold {' '.join('%.2f'%e[:k].sum() for k in (1,2,3,5))}")
# leave-one-region-out predictor from the two mean directions
allp=[];alld=[];allk=[]
for r in sorted(set(reg)):
    tr=reg!=r; te=reg==r; uL=X[tr&(K=="labels")].mean(0); uL/=np.linalg.norm(uL); uC=X[tr&bad].mean(0); uC/=np.linalg.norm(uC); c=uL@uC; uCo=uC-c*uL; uCo/=np.linalg.norm(uCo)
    A=np.c_[X[tr]@uL, X[tr]@uCo, np.ones(tr.sum())]; co=np.linalg.lstsq(A,dag[tr],rcond=None)[0]; pred=np.c_[X[te]@uL,X[te]@uCo,np.ones(te.sum())]@co; allp+=list(pred); alld+=list(dag[te]); allk+=list(K[te])
    print(f"  held-out {r}: cos(mean label direction, mean collapse direction) {c:+.2f}; Spearman(predicted, true change) {spearmanr(pred,dag[te])[0]:+.2f} (n={te.sum()})")
allp=np.array(allp); alld=np.array(alld); print("  pooled: Spearman %.2f, R2 %.2f"%(spearmanr(allp,alld)[0],1-((alld-allp)**2).sum()/((alld-alld.mean())**2).sum()))
from sklearn.metrics import roc_auc_score
sc=[];yy=[]
for r in sorted(set(reg)):
    tr=reg!=r; te=reg==r; uC=X[tr&bad].mean(0)-X[tr&~bad].mean(0); uC/=np.linalg.norm(uC); sc+=list(X[te]@uC); yy+=list(bad[te])
print("collapse recognisable from the layer's weights alone (direction from other regions): AUROC %.3f"%roc_auc_score(yy,sc))
# sub-parts of the layer
print("\nshare of squared update by part of the layer (first 3x3x3 filters 432 w; second filters 6,912 w; norm 64; depth attention 17):")
for k in ("labels","lsgrad","i5","traces_online"):
    m=K==k; tot=(X[m]**2).sum(1); print(f"  {k:14s} "+"  ".join(f"{n.replace('depth_fusion.','')}: {np.mean((Xall[m][:,p]**2).sum(1)/tot):.3f}" for n,p in parts.items()))
