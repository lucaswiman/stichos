import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, json, glob, pickle
from sklearn.metrics import average_precision_score as aps
from scipy.stats import spearmanr
from wlib import *; from weave_index import *
import holdout
z=np.load(f"{R}/outputs/scorer_loss/pilot/s1_ds4_lab.npz"); ink,sup=z["ink"],z["sup"]
FR=[(y,x) for y in range(0,2049,512) for x in (1536,2048)]
A2=f"{R}/outputs/scorer_loss/A2"
def idx_frames(P,pitch=9.6):
    # per-frame index on the 10 HOLD frames; plus whole-half
    return np.array([weave_index(P[y:y+1024,x:x+1024],pitch) for y,x in FR])
rows=[]
for d in sorted(glob.glob(f"{A2}/*/eval.json")):
    a=os.path.basename(os.path.dirname(d)); e=json.load(open(d))
    for k in sorted((k for k in e if k.isdigit()),key=int):
        f=f"{A2}/{a}/map{int(k):03d}.npy"
        if not os.path.exists(f): continue
        P=np.load(f).astype(np.float32); fi=idx_frames(P)
        r=dict(run=a,step=int(k),W_hold_frames=float(fi.mean()),W_full=weave_index(P),W_left=weave_index(P[:,:1536]),W_right=weave_index(P[:,1536:]),
               apL=e[k]["ADAPT"]["AP"],apR=e[k]["HOLD"]["AP"],ratio=ridge_ratio(P))
        rows.append(r); print(r,flush=True)
pickle.dump(rows,open(f"{OUT}/q3_r1_rows.pkl","wb"))
