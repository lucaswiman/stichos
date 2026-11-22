"""Matched comparisons of binary, three-way and factored surface ink readouts."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter
import torch
from torch import nn
from torch.nn import functional as F
from ink_generalization_data import DATA, RUN as PARENT
from ink_generalization_model import DONORS, Model, crop, norm, reset, tensor, volume

OUT=PARENT.parent/"ink_multiclass"
ARMS=("binary","three_way","two_heads")


class Reader(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.backbone=Model()
        self.material=nn.Conv2d(32,1,1)
        nn.init.zeros_(self.material.weight)
        nn.init.zeros_(self.material.bias)

    def fields(self,x):
        h=self.backbone.decoded_features(x)
        logits=torch.cat((self.backbone.ink(h),self.material(h)),dim=1)
        return F.interpolate(logits,scale_factor=2,mode="bilinear",align_corners=False).float()

    def log_probs(self,fields):
        ink,material=fields.unbind(1)
        if self.arm=="three_way":
            # Identifiable three-way softmax with bare as the reference logit.
            return F.log_softmax(torch.stack((-material,torch.zeros_like(ink),ink),dim=1),dim=1)
        # P(inked surface) = P(surface) P(ink | surface).
        return torch.stack((F.logsigmoid(-material),
                            F.logsigmoid(material)+F.logsigmoid(-ink),
                            F.logsigmoid(material)+F.logsigmoid(ink)),dim=1)

    def forward(self,x):
        f=self.fields(x)
        if self.arm=="binary":
            return f[:,0]
        logp=self.log_probs(f)
        return logp[:,2]-torch.logsumexp(logp[:,:2],dim=1)


def train_data(i):
    d=DATA/str(i)
    cls=np.load(d/"class.npy")
    mask=np.load(d/"mask.npy",mmap_mode="r")
    labels=np.full(cls.shape,255,dtype="uint8")
    labels[cls>0]=cls[cls>0]
    outside=maximum_filter(mask,size=9)==0
    labels[outside]=0
    # Extra windows straddle the rendered sheet boundary and avoid donor calibration blocks.
    g=np.mgrid[36:len(mask)-36:5,36:mask.shape[1]-36:5].reshape(2,-1).T
    y,x=g.T
    inside=mask==255
    near=minimum_filter(inside,size=21)!=maximum_filter(inside,size=21)
    keep=(near[y,x] & (((3*(y//256)+7*(x//256))%9)>=2) &
          (np.minimum.reduce([y%256,x%256,255-y%256,255-x%256])>=34))
    return volume(i),labels,dict(np.load(d/"pairs.npz")),g[keep]


def train(seed,arm,steps):
    rng=reset(seed)
    data={i:train_data(i) for i in DONORS}
    hard={i:np.flatnonzero(d[2]["hard"]) for i,d in data.items()}
    net=Reader(arm).cuda()
    net.backbone.load_state_dict(torch.load(PARENT/"ssl_paris.pt",weights_only=True))
    net.backbone.freeze_prefix()
    for module in (net.backbone.stem,net.backbone.fine,net.backbone.middle,net.backbone.tokens):
        module.requires_grad_(True)
    net.backbone.reconstruct.requires_grad_(False)
    net.material.requires_grad_(arm!="binary")
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.0008,weight_decay=.015)
    counts=np.zeros(3,"int64")
    for step in range(1,steps+1):
        samples=[]
        for i in rng.choice(DONORS,12):
            pair=data[i][2]
            j=rng.choice(hard[i]) if rng.random()<.60 else rng.integers(len(pair["ink"]))
            samples.extend((i,*pair[k][j]) for k in ("ink","bare"))
        for i in rng.choice(DONORS,6):
            edges=data[i][3]
            samples.append((i,*edges[rng.integers(len(edges))]))
        inputs=[];labels=[]
        for i,y,x in samples:
            v,l,_,_=data[i]
            turn=int(rng.integers(4));flip=rng.random()<.5
            planes=np.clip(np.arange(12)+rng.choice([-1,0,0,0,1]),0,11)
            def aug(a):
                a=np.rot90(a,turn,axes=(-2,-1))
                return a[...,::-1] if flip else a
            inputs.append(aug(crop(v,y,x)[planes]))
            labels.append(aug(crop(l,y,x))[16:48,16:48])
        y=tensor(labels).long()
        counts+=np.bincount(np.stack(labels).ravel(),minlength=256)[:3]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            f=net.fields(norm(tensor(inputs)))[:,:,16:48,16:48]
            if arm=="binary":
                use=y!=255
                loss=F.binary_cross_entropy_with_logits(f[:,0][use],(y[use]==2).float())
            else:
                loss=F.nll_loss(net.log_probs(f),y,ignore_index=255)
            # Compare ink and bare centers with the same conditional ink-vs-bare logit.
            center=f[:24,0,14:19,14:19].mean((1,2))
            loss+=.2*F.softplus(center[1::2]-center[::2]).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.param_groups[0]["lr"]=.0008*(.15+.85*(1+np.cos(step*np.pi/steps))/2)
        opt.step()
    OUT.mkdir(exist_ok=True,parents=True)
    torch.save(net.state_dict(),OUT/f"{arm}_{seed}.pt")
    info=dict(arm=arm,seed=seed,steps=steps,counts=counts.tolist(),edge_centers={str(i):len(v[3]) for i,v in data.items()})
    (OUT/f"{arm}_{seed}.json").write_text(json.dumps(info,indent=2))
    print(info,flush=True)


def reader(arm,seed):
    net=Reader(arm).cuda().eval()
    net.load_state_dict(torch.load(OUT/f"{arm}_{seed}.pt",weights_only=True))
    return net


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int)
    p.add_argument("arms",nargs="+",choices=ARMS)
    p.add_argument("--steps",type=int,default=2200)
    a=p.parse_args()
    for arm in a.arms:
        train(a.seed,arm,a.steps)
