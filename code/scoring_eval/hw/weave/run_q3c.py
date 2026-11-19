import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, json, glob, pickle
from sklearn.metrics import average_precision_score as aps
from wlib import *; from weave_index import *
L3=f"{R}/outputs/scoring_eval/L3"; LAB=np.load(f"{L3}/frame_lab.npy"); fr=json.load(open(f"{L3}/frames.json")); pitch=[f["pitch"] for f in fr]
def ap(P,l): m=l>0; return aps(l[m]==2,P[m].astype(np.float32))
res={}
names=[("E6",os.path.basename(f)[:-4]) for f in sorted(glob.glob(f"{R}/outputs/scoring_eval/E6/maps/*.npy"))]+[("L3",os.path.basename(f)[:-4]) for f in sorted(glob.glob(f"{L3}/maps/*.npy"))]
for g,n in names:
    P=np.load(f"{R}/outputs/scoring_eval/{g}/maps/{n}.npy").astype(np.float32)
    W=np.array([weave_index(P[i],pitch[i],T=512) for i in range(48)]); A=np.array([ap(P[i],LAB[i]) for i in range(48)]); rr=np.array([ridge_ratio(P[i],pitch[i]) for i in range(48)])
    res[f"{g}/{n}"]=dict(W=W,AP=A,ratio=rr); print(g,n,W.mean().round(4),A.mean().round(4),flush=True)
pickle.dump(res,open(f"{OUT}/q3_o3.pkl","wb"))
