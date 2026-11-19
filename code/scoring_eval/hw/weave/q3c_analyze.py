import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pickle; from scipy.stats import spearmanr, pearsonr; from wlib import *
res=pickle.load(open(f"{OUT}/q3_o3.pkl","rb")); ks=list(res); W=np.array([res[k]["W"].mean() for k in ks]); A=np.array([res[k]["AP"].mean() for k in ks]); rr=np.array([res[k]["ratio"].mean() for k in ks])
for k,w,a in zip(ks,W,A): print(f"{k:28s} W={w:.4f} AP={a:.4f}")
lad=np.array([k.startswith("L3") for k in ks]); e6=~lad
def sp(x,y): return spearmanr(x,y).correlation, pearsonr(x,y)[0]
print("all33 (-W vs AP) spearman,pearson",sp(-W,A),"n",len(ks)); print("E6 only",sp(-W[e6],A[e6])); print("ladder only",sp(-W[lad],A[lad]))
ladmain=np.array([k.startswith("L3/main") for k in ks]); print("main_s* ladder (7)",sp(-W[ladmain],A[ladmain]))
# per-frame pooled within-map-pair concordance
import json
# median instead of mean
Wm=np.array([np.median(res[k]["W"]) for k in ks]); print("median over frames",sp(-Wm,A))
print("ratio-based all33",sp(-rr,A))
for k in ks:
    if k.startswith("L3/main"): print(k, round(res[k]["W"].mean(),4), round(res[k]["AP"].mean(),3))
