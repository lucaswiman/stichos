import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pickle, json; from scipy.stats import spearmanr, pearsonr
from wlib import *; import holdout
rows=pickle.load(open(f"{OUT}/q3_r1_rows.pkl","rb"))
print("run step W_hold W_full apL apR")
for r in rows: print(f"{r['run']:12s}{r['step']:4d} {r['W_hold_frames']:.4f} {r['W_full']:.4f} {r['apL']:.3f} {r['apR']:.3f}")
# 53 checkpoints as in a2_data
sel=[r for r in rows if not (r['step']==0 and r['run']!='none') and not r['run'].startswith('i5')]
print(len(sel))
key=[(r['run'],r['step']) for r in sel]; ap=np.array([r['apR'] for r in sel]); sc=-np.array([r['W_hold_frames'] for r in sel])
print("Spearman(-W,apR)",spearmanr(sc,ap).correlation, "a2_stats",holdout.a2_stats(sc,ap,key))
sel53=[r for r in sel if not r['run'].endswith('_R')]; print(len(sel53), [r['run'] for r in sel53 if r['step']==100])
for nm,S_ in (("61 all",sel),("53 (no *_R)",sel53)):
    key=[(r['run'],r['step']) for r in S_]; ap=np.array([r['apR'] for r in S_]); out={}
    for fld in ("W_hold_frames","W_right","W_full","ratio"):
        sc=-np.array([r[fld] for r in S_]); out[fld]=holdout.a2_stats(sc,ap,key)
    print(nm,out)
    apl=np.array([r['apL'] for r in S_]); print("  vs ADAPT-half AP: Spearman(-W_left, apL)",spearmanr(-np.array([r['W_left'] for r in S_]),apl).correlation)
    # excluding the collapsed/oracle: within non-collapsed
    m=ap>0.5; print("  among checkpoints with apR>0.5 (n=%d): Spearman"%m.sum(), spearmanr(-np.array([r['W_hold_frames'] for r in S_])[m],ap[m]).correlation)
pickle.dump(dict(sel=sel,sel53=sel53),open(f"{OUT}/q3_r1_sel.pkl","wb"))
