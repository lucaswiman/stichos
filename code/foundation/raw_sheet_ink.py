"""Fit donor ink only on registered surfaces, then export predictions without target ink labels."""
import argparse
import hashlib
import json
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F
from raw_sheet_model import ROOT,OUT,load_model,normalize

DATA=ROOT/"data/paris_transfer"
SEEDS=(38,81)
OFFSETS=np.arange(-24,25,8,dtype=np.float32)
PRIOR=np.exp(-.5*(OFFSETS/12)**2);PRIOR/=PRIOR.sum()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(v,grid):
    return F.grid_sample(v.float(),grid,mode="bilinear",padding_mode="border",align_corners=False).permute(0,2,3,4,1)


@torch.inference_mode()
def extract(recto=False,volumes=None,g=None):
    if volumes is None:
        volumes=np.load(DATA/"ct.npy",mmap_mode="r")
    if g is None:
        g=np.load(DATA/"regions.npz")["points"]
    if recto:
        from raw_sheet_recto import load_recto
        models=[load_recto(s,recto=="adapt") for s in SEEDS]+[load_model(s,True) for s in SEEDS]
    else:
        models=[load_model(s,r) for r in (False,True) for s in SEEDS]
    features={k:[] for k in ("native","trained38","trained81","random38","random81","surface38","surface81")}
    for start in range(0,len(g),4):
        x=torch.from_numpy(np.array(volumes[start:start+4])).cuda().float()[:,None]
        pos=g[start:start+4]
        coords=pos[:,1:2]+(pos[:,2:3]-pos[:,:1])*(OFFSETS[None,:,None,None,None]/115.2)
        assert np.isfinite(coords).all()
        q=torch.from_numpy((2*(coords[...,::-1].copy()+.5)/120-1).astype("float32")).cuda()
        small=normalize(F.adaptive_avg_pool3d(x,36))
        x=normalize(x)
        fields=[sample(x,q)]
        def box(v,k):
            for axis in range(3):
                shape=[1,1,1];shape[axis]=k
                pad=[0,0,0];pad[axis]=k//2
                v=F.avg_pool3d(v,shape,1,pad)
            return v
        for k in (3,7,13):
            mean=box(x,k)
            sd=(box(x*x,k)-mean.square()).clamp_min(0).sqrt()
            fields.extend((sample(mean,q),sample(sd,q)))
        features["native"].append(torch.cat(fields,-1).cpu().numpy())
        for name,m in zip(("trained38","trained81","random38","random81"),models):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                if recto and name.startswith("trained"):
                    z,face,h=m(small)
                    support=(1-z.float().softmax(1)[:,0:1])*face.float().sigmoid()
                else:
                    z,h=m(small)
                    support=z.float().softmax(1)[:,2:3]
            features[name].append(sample(h,q).cpu().numpy())
            if name.startswith("trained"):
                features["surface"+name[-2:]].append(sample(support,q).cpu().numpy())
    return {k:np.concatenate(v) for k,v in features.items()}


def collapse(f,w):
    mu=(f*w).sum(1)
    sd=np.maximum(((f-mu[:,None])**2*w).sum(1),0)**.5
    return np.concatenate([mu,sd],axis=-1)


def fit(x,labels,donors):
    idx=labels["index"];mask=labels["known"];y=labels["ink"][mask]
    f=x[idx][mask].astype(np.float64)
    weights=np.empty(mask.shape)
    for i,d in enumerate(donors):
        weights[i]=1/(np.sum(donors==d)*mask[i].sum())
    weights=weights[mask];weights*=300/weights.sum()
    mean=np.average(f,axis=0,weights=weights)
    sd=np.sqrt(np.average((f-mean)**2,axis=0,weights=weights)).clip(.025)
    lr=LogisticRegression(C=1,solver="lbfgs",max_iter=300)
    lr.fit((f-mean)/sd,y,sample_weight=weights)
    logit=((x-mean)/sd)@lr.coef_[0]+lr.intercept_[0]
    score=1/(1+np.exp(-np.clip(logit,-50,50)))
    return score.astype(np.float32),dict(mean=mean.tolist(),sd=sd.tolist(),weights=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]))


def produce(recto=False):
    prefix='adapt_recto_' if recto=='adapt' else 'recto_' if recto else ''
    torch.set_num_threads(2)
    labels=dict(np.load(DATA/"donor_truth.npz"))
    rows=json.loads((DATA/"plan.json").read_text())["rows"]
    donors=np.array([rows[i]["object"] for i in labels["index"]]);assert "PHercParis4" not in donors
    features=extract(recto)
    raw=features["native"]
    prior=PRIOR[None,:,None,None,None]
    result={};probes={}
    result["ink_only"],probes["ink_only"]=fit(collapse(raw,prior),labels,donors)
    for seed in SEEDS:
        s=str(seed)
        support=features["surface"+s]
        mass=(support*prior).sum(1)[...,0]
        weights=support*prior/np.maximum(mass[:,None,:,:,None],1e-8)
        geom=np.concatenate([raw,features["trained"+s]],axis=-1)
        rand=np.concatenate([raw,features["random"+s]],axis=-1)
        for name,f,w in (("random",rand,prior),("geometry_ungated",geom,prior),("conditional",geom,weights)):
            values,probe=fit(collapse(f,w),labels,donors)
            result[name+s]=values;probes[name+s]=probe
        result["surface"+s]=mass
        result["joint"+s]=result["conditional"+s]*mass
        # Fixed ink readout, same features, changed depth weighting only.
        v=collapse(geom,prior)
        p=probes["conditional"+s]
        z=((v-np.asarray(p["mean"]))/np.asarray(p["sd"]))@np.array(p["weights"])+p["intercept"]
        result["gate_removed"+s]=(1/(1+np.exp(-np.clip(z,-50,50)))).astype(np.float32)
    for name in ("random","geometry_ungated","conditional","surface","joint","gate_removed"):
        result[name]=np.mean([result[name+str(s)] for s in SEEDS],axis=0)
    np.savez_compressed(OUT/(prefix+"ink_scores.npz"),**result)
    (OUT/(prefix+"ink_readouts.json")).write_text(json.dumps(probes))
    meta=dict(donors=sorted(set(donors)),target="PHercParis4",depth_um=OFFSETS.tolist(),
              weights={str(s):digest(OUT/(("adapt_recto_" if recto=="adapt" else "recto_" if recto else "surface_")+str(s)+".pt")) for s in SEEDS},scores_sha256=digest(OUT/(prefix+"ink_scores.npz")))
    (OUT/(prefix+"ink_lock.json")).write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--recto",action="store_true")
    parser.add_argument("--target-geometry",action="store_true")
    a=parser.parse_args()
    produce("adapt" if a.target_geometry else a.recto)
