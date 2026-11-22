"""Local single-plane texture detection on scans with directly marked crackle."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from torch import nn
from torch.nn import functional as F

from original_crackle_data import CACHE, DATA, OUT, readcase
from train_cubes import atomic,write_json

SIDE=64
CORE=32
TRAIN=("0926","1321","4424")


def group(key):
    return "4424" if key.startswith("4424") else key.split("_")[0]


def normalize(im):
    """Compress detector dynamic range. Geometry, labels and coordinates are absent."""
    im=im.astype(np.float32)
    lo,hi=np.percentile(im,[.5,99.5])
    return np.clip((im-float(lo))/max(float(hi-lo),1e-6),0,1).astype(np.float32)


def features(im):
    # Local contrast normalization removes differences in CT image transfer curves.
    # Keep a fine band and residuals relative to three local surround widths.
    x=normalize(im)
    result=[]
    for s in (1.2,4.,12.):
        mean=cv2.GaussianBlur(x,(0,0),s)
        dev=np.sqrt(np.maximum(cv2.GaussianBlur(x*x,(0,0),s)-mean**2,0)+.00012)
        result.append(np.clip((x-mean)/dev,-4,4))
    return np.stack(result)


class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.seq=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(4,width),nn.SiLU(),
                               nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(4,width))
    def forward(self,x):
        return F.silu(x+self.seq(x))


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(nn.Conv2d(3,20,3,padding=1),nn.GroupNorm(4,20),nn.SiLU(),Residual(20))
        self.second=nn.Sequential(nn.Conv2d(20,32,4,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),Residual(32))
        self.third=nn.Sequential(nn.Conv2d(32,48,4,stride=2,padding=1),nn.GroupNorm(4,48),nn.SiLU(),Residual(48))
        self.embed=nn.Conv2d(48,64,2,stride=2)
        self.transformer=nn.Sequential(*(nn.TransformerEncoderLayer(64,4,128,dropout=0,batch_first=True,
                                          norm_first=True,activation="gelu") for _ in range(2)))
        self.merge=nn.Sequential(nn.Conv2d(64+48,48,3,padding=1),nn.GroupNorm(4,48),nn.SiLU(),Residual(48))
        self.decode=nn.Sequential(nn.Conv2d(48+32,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU())
        self.output=nn.Sequential(nn.Conv2d(32+20,24,3,padding=1),nn.GroupNorm(4,24),nn.SiLU(),nn.Conv2d(24,1,1))

    def forward(self,x):
        a=self.first(x);b=self.second(a);c=self.third(b);d=self.embed(c)
        z=self.transformer(d.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(d)
        def join(v,skip):
            return torch.cat([F.interpolate(v,size=skip.shape[-2:],mode="bilinear",align_corners=False),skip],dim=1)
        p=self.merge(join(z,c));p=self.decode(join(p,b))
        return self.output(join(p,a))[:,0]


def dataset(keys):
    data=[]
    for k in keys:
        im,label=readcase(k)
        if min(im.shape)<SIDE:
            continue
        pos=np.argwhere(label[32:-32:3,32:-32:3]>0)*3+32
        if not len(pos):
            continue
        data.append((features(im),label.astype("uint8"),pos,k))
    return data


def batch(data,rng,n=24):
    a,b=[],[]
    for _ in range(n):
        im,lab,pos,key=data[rng.integers(len(data))]
        if rng.random()<.60:
            y,x=pos[rng.integers(len(pos))]
        else:
            y,x=[rng.integers(32,i-31) for i in lab.shape]
        p=im[:,y-32:y+32,x-32:x+32];t=lab[y-32:y+32,x-32:x+32]
        if rng.random()<.5:p=p[...,::-1];t=t[:,::-1]
        turns=int(rng.integers(4))
        p=np.rot90(p,turns,axes=(-2,-1))*rng.uniform(.8,1.2)
        a.append(p);b.append(np.rot90(t,turns))
    return torch.from_numpy(np.stack(a).astype('float32')).cuda(),torch.from_numpy(np.stack(b)>0).cuda()


@torch.inference_mode()
def scan(model,im,views=True):
    data=features(im)
    h,w=data.shape[-2:]
    data=np.pad(data,((0,0),(16,48),(16,48)),mode="reflect")
    out=np.zeros((h+32,w+32),np.float32)
    coords=[(y,x) for y in range(0,h,32) for x in range(0,w,32)]
    for i in range(0,len(coords),48):
        sites=coords[i:i+48]
        device=next(model.parameters()).device
        x=torch.from_numpy(np.stack([data[:,a:a+64,b:b+64] for a,b in sites])).to(device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            prob=model(x).float().sigmoid()
            if views:
                for k in (1,2,3):
                    prob+=model(x.rot90(k,(-2,-1))).float().sigmoid().rot90(-k,(-2,-1))
                prob/=4
        for (a,b),v in zip(sites,prob[:,16:48,16:48].cpu().numpy()):
            out[a:a+32,b:b+32]=v
    return out[:h,:w]


def train(seed, on_step=None, output_dir=OUT):
    cv2.setNumThreads(1);torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed);rng=np.random.default_rng(64015+seed)
    inventory=json.loads((OUT/"inventory.json").read_text())
    excluded=set(json.loads((OUT/"overlap.json").read_text())["exclude"])
    ids=[k for k in inventory if group(k) in TRAIN and k not in excluded]
    val=[k for k in inventory if group(k)=="5956" and k not in excluded]
    data=dataset(ids);validation=[readcase(k) for k in val]
    model=Detector().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
    best=-1; history=[]
    for i in range(1,1801):
        model.train()
        x,y=batch(data,rng)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(x)[:,16:48,16:48].float()
        y=y[:,16:48,16:48].float()
        bce=F.binary_cross_entropy_with_logits(logits,y,pos_weight=logits.new_tensor(2.))
        p=logits.sigmoid()
        dice=1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
        loss=bce+.35*dice
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        opt.param_groups[0]["lr"]=.0008*min(i/60,1)*(.12+.88*(1+np.cos(i*np.pi/1800))/2)
        opt.step()
        if on_step is not None:
            on_step(i, model, loss.detach())
        if i in (200,500,900,1400,1800):
            model.eval()
            aps=[float(average_precision_score(yy[::3,::3].ravel()>0,scan(model,im,False)[::3,::3].ravel()))
                 for im,yy in validation]
            history.append(dict(step=i,ap=aps,training_loss=float(loss.detach())))
            if np.mean(aps)>best:
                best=np.mean(aps); selected=i
                atomic(output_dir/f"texture_{seed}.pt",lambda f:torch.save(model.state_dict(),f))
            print(seed,i,aps,flush=True)
    write_json(output_dir/f"training_{seed}.json",dict(seed=seed,train=ids,validation=val,selected=selected,history=history))


def load(seed,device="cuda"):
    model=Detector().to(device).eval()
    model.load_state_dict(torch.load(OUT/f"texture_{seed}.pt",map_location="cpu",weights_only=True))
    return model


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=0)
    train(parser.parse_args().seed)
