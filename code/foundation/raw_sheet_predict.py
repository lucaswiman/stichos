"""Predict material and conditional ink in a native 120³ Cartesian CT cube."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from raw_sheet_model import OUT,load_model,normalize
from raw_sheet_recto import load_recto
from raw_sheet_ink import PRIOR,SEEDS,extract,collapse


@torch.inference_mode()
def predict(cube,center,normal,variant="boundary",pitch=2.4):
    if cube.shape!=(120,)*3 or center.shape!=normal.shape or center.ndim!=3 or center.shape[-1]!=3:
        raise ValueError("Expected a 120³ CT cube and H × W × 3 ZYX arrays for mesh and normal")
    if not 2.35<=pitch<=2.45:
        raise ValueError("Input sampling must match the tested native CT pitch of about 2.4 µm")
    if not np.isfinite(cube).all():
        raise ValueError("CT cube has nonfinite values")
    length=np.linalg.norm(normal,axis=-1,keepdims=True)
    valid=np.isfinite(center).all(-1)&np.isfinite(normal).all(-1)&(length[...,0]>1e-6)
    c=np.where(valid[...,None],center,59.5).astype("float32")
    axis=np.where(valid[...,None],normal/np.maximum(length,1e-6),0).astype("float32")/pitch
    ends=np.stack([c-24*axis,c+24*axis])
    valid&=((ends>=3.5)&(ends<=115.5)).all((0,3))
    g=(c[None]+np.array([-57.6,0,57.6],dtype="float32")[:,None,None,None]*axis[None])[None]
    kind={"boundary":False,"recto":True,"adapt":"adapt"}[variant]
    prefix={"boundary":"","recto":"recto_","adapt":"adapt_recto_"}[variant]
    features=extract(kind,cube[None],g)
    params=json.loads((OUT/(prefix+"ink_readouts.json")).read_text())
    gap=[];surface=[];iface=[];cond=[];joint=[]
    xx=normalize(F.adaptive_avg_pool3d(torch.from_numpy(cube.astype("float32")).cuda()[None,None],36))
    for seed in SEEDS:
        s=str(seed)
        support=features["surface"+s]*PRIOR[None,:,None,None,None]
        mass=support.sum(1)[...,0]
        f=collapse(np.concatenate((features["native"],features["trained"+s]),axis=-1),support/np.maximum(mass[:,None,:,:,None],1e-8))
        h=params["conditional"+s];logits=((f-h["mean"])/h["sd"])@np.array(h["weights"])+h["intercept"]
        ink=1/(1+np.exp(-np.clip(logits,-50,50)))
        cond.append(ink[0]);joint.append((mass*ink)[0]);surface.append(mass[0])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            if kind:
                z,r,_=load_recto(seed,kind=="adapt")(xx)
                interface=(1-z.float().softmax(1)[:,:1])*r.float().sigmoid()
            else:
                z,_=load_model(seed)(xx);interface=z.float().softmax(1)[:,2:3]
            gap.append(z.float().softmax(1)[0,0].cpu().numpy());iface.append(interface[0,0].cpu().numpy())
    def on_chart(a):
        return np.where(valid,np.mean(a,axis=0),np.nan).astype("float32")
    return dict(valid=valid,conditional_ink=on_chart(cond),joint_ink=on_chart(joint),surface_support=on_chart(surface),
                gap_volume=np.mean(gap,axis=0),interface_volume=np.mean(iface,axis=0))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cube",type=Path,help="Native ZYX 120³ CT array (.npy)")
    p.add_argument("mesh",type=Path,help="NPZ of center_zyx and normal_zyx in local cube coordinates")
    p.add_argument("output",type=Path)
    p.add_argument("--variant",choices=("boundary","recto","adapt"),default="boundary")
    p.add_argument("--pitch",type=float,default=2.4)
    a=p.parse_args();torch.set_num_threads(2)
    m=np.load(a.mesh)
    np.savez_compressed(a.output,**predict(np.load(a.cube),m["center_zyx"],m["normal_zyx"],a.variant,a.pitch))
