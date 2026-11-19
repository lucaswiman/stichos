import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, pickle, glob; from sklearn.metrics import average_precision_score as aps
from wlib import *; from weave_index import *; from notch import *
L3=f"{R}/outputs/scoring_eval/L3"; LAB=np.load(f"{L3}/frame_lab.npy"); fr=json.load(open(f"{L3}/frames.json")); pitch=[f["pitch"] for f in fr]
def apm(P,l): m=l>0; return aps(l[m]==2,P[m].astype(np.float32))
def var(P,p):
    gr,g=ring_gain(P,p); f_mm=np.arange(len(g))/512*1000/p; lo=np.clip((f_mm-4)/2.0,0,1); g0=1-lo   # full removal of wedge for r>=6 cyc/mm
    y0,E0,F=apply_notch(P,p,g0); s=blur_matching(F,E0,P.shape)
    return {"notch0":(y0,E0),"blur(match notch0)":(gblur(P,s),E0),"blur16px(ref)":(gblur(P,16.0),None),"notch0 rot45":(apply_notch(P,p,g0,tilt=45.0)[0],None),"notch0 rot20":(apply_notch(P,p,g0,tilt=20.0)[0],None)}
out={}
z=np.load(f"{R}/outputs/scorer_loss/pilot/s1_ds4_lab.npz"); z2=np.load(f"{R}/outputs/scorer_loss/pilot_r2/s1_ds4_lab.npz")
for tag,fn,zz in (("R1 weak none","A2/none/map000",z),("R2 weak none","A2_r2/none/map000",z2),("R1 ent_s0 100","A2/ent_s0/map100",z),("R1 d3_s1 100","A2/d3_s1/map100",z)):
    P=np.load(f"{R}/outputs/scorer_loss/{fn}.npy").astype(np.float32); ink,sup=zz["ink"],zz["sup"]; row={}
    for nm,(Pv,E) in [("orig",(P,0))]+list(var(P,9.6).items()):
        d={"E":E,"W":weave_index(Pv)}
        for hn,sl in (("L",slice(0,1536)),("R",slice(1536,3072))): m=sup[:,sl]; d["AP_"+hn]=float(aps(ink[:,sl][m],Pv[:,sl][m]))
        row[nm]=d
    out[tag]=row; print(tag,{k:{a:(round(b,4) if b is not None else None) for a,b in v.items()} for k,v in row.items()},flush=True)
for g,n in [("E6","base")]+[("L3",os.path.basename(f)[:-4]) for f in sorted(glob.glob(f"{L3}/maps/*.npy"))]:
    P=np.load(f"{R}/outputs/scoring_eval/{g}/maps/{n}.npy").astype(np.float32); acc={}
    for i in range(48):
        for nm,(Pv,E) in [("orig",(P[i],0))]+list(var(P[i],pitch[i]).items()):
            acc.setdefault(nm,[]).append(apm(Pv,LAB[i]))
    out[f"{g}/{n}"]={k:float(np.mean(v)) for k,v in acc.items()}; print(g,n,{k:round(v,4) for k,v in out[f'{g}/{n}'].items()},flush=True)
pickle.dump(out,open(f"{OUT}/q4b.pkl","wb"))
