"""Inside the depth-fusion layer: do label-free tracing updates fitted in different regions agree with each other when they are right? Can agreement pick the good ones?"""
import json, numpy as np
from scipy.stats import spearmanr
out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
J=json.load(open(f"{out}/deltas.json")); keys=J["keys"]; sizes=J["sizes"]; off=np.cumsum([0]+sizes); df=np.concatenate([np.arange(off[i],off[i+1]) for i,k in enumerate(keys) if k.startswith("depth_fusion")])
X=np.load(f"{out}/deltas2.npy")[:,df]; rows=json.load(open(f"{out}/deltas2.json")); K=np.array([r["kind"] for r in rows]); reg=np.array([r["reg"] for r in rows]); dag=np.array([r["dag"] for r in rows]); nm=np.array([r["name"] for r in rows])
U=X/np.linalg.norm(X,axis=1,keepdims=True); uL=X[K=="labels"].mean(0); uL/=np.linalg.norm(uL)
T=np.where(np.isin(K,["traces","traces_online"])&(np.char.find(nm,"strict")<0))[0]
print("label-free tracing runs: region, name, agreement change at home, cosine with the label direction, mean cosine with tracing runs of OTHER regions, mean cosine with the mean of all other regions' tracing runs")
rowsout=[]
for i in T:
    oth=[j for j in T if reg[j]!=reg[i]]; mo=X[oth].mean(0); mo/=np.linalg.norm(mo); rowsout.append((reg[i],nm[i],dag[i],float(U[i]@uL),float(np.mean(U[oth]@U[i])),float(U[i]@mo)))
for r in sorted(rowsout): print("  %s %-22s %+.3f   %+.3f   %+.3f   %+.3f"%r)
a=np.array([[r[2],r[3],r[4],r[5]] for r in rowsout]); print("Spearman(home change, cosine with others' mean) %.2f; (cosine with label direction, cosine with others' mean) %.2f"%(spearmanr(a[:,0],a[:,3])[0],spearmanr(a[:,1],a[:,3])[0]))
regs=sorted(set(reg[T])); print("\nregion-by-region cosine of the MEAN tracing update (depth-fusion weights):"); M={r:X[[i for i in T if reg[i]==r]].mean(0) for r in regs}
print("      "+"   ".join(regs)+"   | with label direction | mean home change")
for r in regs: print("  "+r+"  "+"  ".join(f"{(M[r]@M[q])/np.linalg.norm(M[r])/np.linalg.norm(M[q]):+.2f}" for q in regs)+f"   | {(M[r]@uL)/np.linalg.norm(M[r]):+.2f}                | {np.mean([dag[i] for i in T if reg[i]==r]):+.3f}")
allm=np.mean([M[r] for r in regs],0); print("mean over the six regions' mean tracing updates: cosine with the label direction %+.3f, length %.2f"%(allm@uL/np.linalg.norm(allm),np.linalg.norm(allm)))
for r in regs:
    o=np.mean([M[q] for q in regs if q!=r],0); print(f"  leaving out {r}: cosine with label direction {o@uL/np.linalg.norm(o):+.3f}")
# same for Idea 5 gradient runs (own-region, one per region)
I=np.where(K=="i5")[0]; print("\nIdea 5 gradient (no anchor), one run per region: region, home change, cosine with label direction"); [print("  %s %+.3f %+.3f"%(reg[i],dag[i],U[i]@uL)) for i in I]
G=np.where(K=="lsgrad")[0]; print("LetterSeg gradient runs: cosine with label direction by region:", {r:round(float(np.mean([U[i]@uL for i in G if reg[i]==r])),3) for r in sorted(set(reg[G]))})
