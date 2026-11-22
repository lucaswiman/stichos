"""Score analytic centre-hole reconstructions on the same spatially held-out 3D cubes."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ct_cubes import DATA, OUT


def interpolate(a):
    visible=np.ones(a.shape,bool)
    visible[16:32,16:32,16:32]=False
    x=np.clip((a-a[visible].mean())/max(3,a[visible].std()),-6,6)
    target=x[16:32,16:32,16:32]
    # All finite differences used to estimate the tangent are in the observed shell.
    shell=np.zeros(a.shape,bool)
    shell[10:38,10:38,10:38]=True
    shell[14:34,14:34,14:34]=False
    grad=np.stack(np.gradient(x),-1)[shell]
    _,eig=np.linalg.eigh(grad.T@grad)
    direction=eig[:,0]
    points=np.indices(target.shape).reshape(3,-1)+16
    ends=[]
    for sign in (1,-1):
        vec=sign*direction
        face=np.where(vec>=0,33.,14.)[:,None]
        dist=np.min(np.where(np.abs(vec[:,None])>1e-7,(face-points)/np.where(np.abs(vec[:,None])>1e-7,vec[:,None],1),np.inf),axis=0)
        q=points+dist*vec[:,None]
        # Every interpolation stencil lies entirely on the visible side of a face.
        ends.append((dist,map_coordinates(x,q,order=1,mode="nearest",prefilter=False)))
    (dl,vl),(dr,vr)=ends
    return target,dict(visible_mean=np.full_like(target,x[visible].mean()),
                       tangent_nearest=np.where(dl<=dr,vl,vr).reshape(target.shape),
                       tangent_linear=((vl*dr+vr*dl)/(dl+dr)).reshape(target.shape))


def loss(t,p):
    def smooth(error):
        d=np.abs(error)
        return np.where(d<1,d*d*.5,d-.5).mean()
    def blocks(x):
        return x.reshape(4,4,4,4,4,4).transpose(0,2,4,1,3,5).reshape(64,64)
    d=blocks(t)-blocks(p)
    return float(smooth(d)+.5*smooth(d-d.mean(1,keepdims=True)))


def main():
    scores={}
    for name,n,_ in json.loads((OUT/"cube_inventory.json").read_text()):
        if not n:
            continue
        with np.load(DATA/"corpus"/(name+".npz")) as f:
            keys=[tuple(k) for k in f["keys"]]
            hold=list(dict.fromkeys(keys))[-2:]
            for a in f["ct"][[k in hold for k in keys]]:
                target,methods=interpolate(a.astype(float))
                for method,pred in methods.items():
                    scores.setdefault(method,[]).append(loss(target,pred))
    out={k:dict(heldout_cubes=len(v),loss=np.mean(v)) for k,v in scores.items()}
    (OUT/"cube_interpolation.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    main()
