import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, glob; from wlib import *; from weave_index import *
ct=load_r1("ct")
print("CT planes W:",[round(weave_index(ct[:,:,p].astype(np.float32)),3) for p in range(0,16,3)], "diag ctrl",[round(weave_index(ct[:,:,p].astype(np.float32),tilt=45),3) for p in (0,8,15)])
for n in ["std","none/map000","oracle_s0/map100","ent_s0/map100","i5_s3/map100","d3_s1/map100","pl_s0/map100"]:
    im=load_r1(n); S,_=spectrum(im); print(n, "W=%.3f diag=%.3f ratio=%.2f tilt=%s"%(weave_index(im,S=S),weave_index(im,tilt=45,S=S),ridge_ratio(im,S=S),estimate_tilt(im,S=S)))
