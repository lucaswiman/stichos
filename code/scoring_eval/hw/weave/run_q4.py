import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, pickle; from sklearn.metrics import average_precision_score as aps
from wlib import *; from weave_index import *; from notch import *
L3=f"{R}/outputs/scoring_eval/L3"; LAB=np.load(f"{L3}/frame_lab.npy"); fr=json.load(open(f"{L3}/frames.json")); pitch=[f["pitch"] for f in fr]
def apm(P,l): m=l>0; return aps(l[m]==2,P[m].astype(np.float32))
def variants(P,pitch):
    gr,_=ring_gain(P,pitch); out={}
    y,E,F=apply_notch(P,pitch,gr); out["notch"]=(y,E)
    s=blur_matching(F,E,P.shape); out["blur(match E)"]=(gblur(P,s),E); out["_sigma"]=s
    for t in (20.0,45.0): y2,E2,_=apply_notch(P,pitch,gr,tilt=t); out[f"notch rot{int(t)}"]=(y2,E2)
    return out
res={}
def r12(tag,P,ink,sup):
    vs=variants(P,9.6); row={"sigma":vs["_sigma"],"W_before":weave_index(P)}
    for nm,Pm in [("orig",(P,0.0))]+[(k,v) for k,v in vs.items() if k!="_sigma"]:
        Pv,E=Pm; d=dict(E=E,W=weave_index(Pv)) if nm!="orig" else dict(E=0,W=row["W_before"])
        for hn,sl in (("L",slice(0,1536)),("R",slice(1536,3072)),("all",slice(0,3072))):
            m=sup[:,sl]; d["AP_"+hn]=float(aps(ink[:,sl][m],Pv[:,sl][m]))
        row[nm]=d
    res[tag]=row; print(tag,json.dumps({k:(v if not isinstance(v,dict) else {a:round(b,4) for a,b in v.items()}) for k,v in row.items()}),flush=True)
z=np.load(f"{R}/outputs/scorer_loss/pilot/s1_ds4_lab.npz"); z2=np.load(f"{R}/outputs/scorer_loss/pilot_r2/s1_ds4_lab.npz")
for nm,fn in (("R1 weak none","A2/none/map000"),("R1 oracle_s0 100","A2/oracle_s0/map100"),("R1 ent_s0 100","A2/ent_s0/map100"),("R1 d3_s1 100","A2/d3_s1/map100"),("R1 pl_s0 100","A2/pl_s0/map100")):
    r12(nm,np.load(f"{R}/outputs/scorer_loss/{fn}.npy").astype(np.float32),z["ink"],z["sup"])
r12("R1 standard",load_r1("std"),z["ink"],z["sup"])
r12("R2 weak none",np.load(f"{R}/outputs/scorer_loss/A2_r2/none/map000.npy").astype(np.float32),z2["ink"],z2["sup"])
r12("R2 standard canon",np.load(f"{R}/outputs/scorer_loss/pilot_r2/canon.npy").astype(np.float32),z2["ink"],z2["sup"])
pickle.dump(res,open(f"{OUT}/q4_r12.pkl","wb"))
# other scroll
import glob
res3={}
names=[("E6","base"),("E6","k4_gam1.41"),("E6","k7_tta")]+[("L3",os.path.basename(f)[:-4]) for f in sorted(glob.glob(f"{L3}/maps/*.npy"))]
for g,n in names:
    P=np.load(f"{R}/outputs/scoring_eval/{g}/maps/{n}.npy").astype(np.float32); acc={}
    for i in range(48):
        vs=variants(P[i],pitch[i])
        for nm,Pm in [("orig",(P[i],0.0))]+[(k,v) for k,v in vs.items() if k!="_sigma"]:
            Pv,E=Pm; acc.setdefault(nm,dict(ap=[],E=[],W=[]))
            acc[nm]["ap"].append(apm(Pv,LAB[i])); acc[nm]["E"].append(E); acc[nm]["W"].append(weave_index(Pv,pitch[i]))
        acc.setdefault("sigma",[]).append(vs["_sigma"])
    res3[f"{g}/{n}"]=acc; print(g,n,{k:(round(float(np.mean(v["ap"])),4),round(float(np.mean(v["E"])),3)) for k,v in acc.items() if k!="sigma"},"sigma",round(float(np.mean(acc["sigma"])),2),flush=True)
    pickle.dump(res3,open(f"{OUT}/q4_o3.pkl","wb"))
