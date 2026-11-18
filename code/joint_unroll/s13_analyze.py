import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/joint_unroll")
import common as C
from scipy.stats import spearmanr
M=f"{C.S1}/maps"; ts=[12,22,27,31,35,40,50]
Rm=np.load(f"{M}/R0_s0.npy"); Dm=cv2.imread(C.BASE,0)[9472:11520,3072:5120].astype(np.float32)/255
P={t:np.load(f"{M}/R3_t{t}.npy") for t in ts}
def fit(sl,t):
    X=np.stack([Rm[sl].ravel(),Dm[sl].ravel(),np.ones(Rm[sl].size)],1); co=np.linalg.lstsq(X,P[t][sl].ravel(),rcond=None)[0]; return co
def mix(sl):
    m=[]
    for t in ts:
        a,b,c=fit(sl,t); m.append(a/(a+b) if abs(a+b)>1e-3 else np.nan)
    return np.array(m)
def cross(m,level):
    for i in range(len(ts)-1):
        if np.isfinite(m[i]) and np.isfinite(m[i+1]) and (m[i]-level)*(m[i+1]-level)<=0 and m[i]!=m[i+1]: return ts[i]+(level-m[i])*(ts[i+1]-ts[i])/(m[i+1]-m[i])
    return np.nan
full=(slice(0,2048),slice(0,2048)); mg=mix(full); out=dict(global_m=mg.tolist(),global_tstar=cross(mg,.5),global_width=cross(mg,.9)-cross(mg,.1))
cells=[];cs=512
for i in range(4):
    for j in range(4):
        sl=(slice(i*cs,(i+1)*cs),slice(j*cs,(j+1)*cs))
        if (Rm[sl]>.5).mean()<.05 or (Dm[sl]>.5).mean()<.05: continue
        m=mix(sl); sub=[]
        for par in (0,1):  # alternate 128 px sub-blocks (checkerboard)
            X=[];Y=[]
            for ii in range(4):
                for jj in range(4):
                    if (ii+jj)%2==par:
                        s2=(slice(i*cs+ii*128,i*cs+(ii+1)*128),slice(j*cs+jj*128,j*cs+(jj+1)*128)); X.append(s2)
            mm=[]
            for t in ts:
                A=np.concatenate([np.stack([Rm[s].ravel(),Dm[s].ravel(),np.ones(128*128)],1) for s in X]); y=np.concatenate([P[t][s].ravel() for s in X]); a,b,c=np.linalg.lstsq(A,y,rcond=None)[0]; mm.append(a/(a+b) if abs(a+b)>1e-3 else np.nan)
            sub.append(cross(np.array(mm),.5))
        cells.append(dict(i=i,j=j,m=m.tolist(),tstar=cross(m,.5),width=cross(m,.9)-cross(m,.1),t_a=sub[0],t_b=sub[1]))
out["cells"]=cells
w=np.array([c["width"] for c in cells]); out["n_cells"]=len(cells); out["frac_width_le16"]=float(np.mean(w<=16)) if len(w) else None; out["frac_width_nan"]=float(np.mean(~np.isfinite(w))) if len(w) else None
ta=np.array([c["t_a"] for c in cells]); tb=np.array([c["t_b"] for c in cells]); ok=np.isfinite(ta)&np.isfinite(tb)
out["spearman_tstar_halves"]=float(spearmanr(ta[ok],tb[ok])[0]) if ok.sum()>3 else None; out["n_ok_halves"]=int(ok.sum())
# scores
from e3_score import full_sig
d2m=C.d2_models(); n=94; sc=[]
for t in ts:
    Pw=cv2.resize(P[t],(n,n),interpolation=cv2.INTER_AREA).astype(np.float32)
    sc.append(dict(t=t,D2=C.d2_logit_np(d2m,C.E.rank_maps_eq(Pw,np.ones(Pw.shape,bool))[1]),B2=full_sig(Pw,np.ones(Pw.shape,bool),False,0.0)["B2"],T10=float(C.letter_t10(Pw,[(0,0,n)])[0])))
for nm,A in (("R",Rm),("D",Dm)):
    Pw=cv2.resize(A,(n,n),interpolation=cv2.INTER_AREA).astype(np.float32); sc.append(dict(t=nm,D2=C.d2_logit_np(d2m,C.E.rank_maps_eq(Pw,np.ones(Pw.shape,bool))[1]),B2=full_sig(Pw,np.ones(Pw.shape,bool),False,0.0)["B2"],T10=float(C.letter_t10(Pw,[(0,0,n)])[0])))
out["scores"]=sc
sharp=bool(out["frac_width_le16"] is not None and out["frac_width_le16"]>=0.7 and (out["spearman_tstar_halves"] or 0)>=0.5); out["sharp"]=sharp
json.dump(out,open(f"{C.S1}/s13.json","w"),indent=1,default=float)
md=["global m(t) for t=%s: %s ; t*=%.1f width(0.1-0.9)=%.1f"%(ts,np.round(mg,2).tolist(),out["global_tstar"],out["global_width"]),
 "cells with >=5%% ink in both: %d ; width<=16 in %.0f%% ; width undefined in %.0f%% ; Spearman t* between alternate sub-block fits: %s (n=%d)"%(out["n_cells"],100*(out["frac_width_le16"] or 0),100*(out["frac_width_nan"] or 0),out["spearman_tstar_halves"],out["n_ok_halves"]),
 "| map | D2 (94px frame) | B2 | T10 |","|---|---|---|---|"]+[f"| {s['t']} | {s['D2']:.2f} | {s['B2']:.3f} | {s['T10']:.3f} |" for s in sc]
open(f"{C.S1}/s13_table.md","w").write("\n".join(md)+"\n"); print("\n".join(md)); print("sharp",sharp)
