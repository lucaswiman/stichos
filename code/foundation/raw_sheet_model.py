"""Learn dense classifications of measured gap, sheet interior and annotated interface."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
DATA=Path(os.environ.get("RAW_SHEET_DATA",ROOT/"data/raw_sheet"))
OUT=ROOT/"outputs/foundation/raw_sheet"


def normalize(x):
    return ((x-x.mean((2,3,4),keepdim=True))/x.std((2,3,4),keepdim=True).clamp_min(1)).clamp(-5,5)


def conv(cin,cout,stride=1):
    return nn.Sequential(nn.Conv3d(cin,cout,3,stride,1),nn.GroupNorm(4,cout),nn.GELU())


class SheetTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow=conv(1,8)
        self.patch=conv(8,20,2)
        self.tokens=nn.Conv3d(20,64,3,3)
        self.attention=nn.ModuleList([nn.TransformerEncoderLayer(64,4,128,dropout=0,batch_first=True,
                                      activation="gelu",norm_first=True) for _ in range(2)])
        self.context=conv(84,20)
        self.local=conv(28,12)
        self.classify=nn.Conv3d(12,3,1)

    def forward(self,x):
        a=self.shallow(x)
        b=self.patch(a)
        t=self.tokens(b)
        z=t.flatten(2).transpose(1,2)
        for block in self.attention:
            z=block(z)
        def up(h,skip):
            return torch.cat([F.interpolate(h,size=skip.shape[-3:],mode="trilinear",align_corners=False),skip],1)
        h=self.context(up(z.transpose(1,2).reshape_as(t),b))
        f=self.local(up(h,a))
        return self.classify(f),f


def load_model(seed,random=False):
    torch.manual_seed(seed)
    m=SheetTransformer().cuda().eval()
    if not random:
        m.load_state_dict(torch.load(OUT/f"surface_{seed}.pt",weights_only=True))
    return m


def train(seed,steps):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    rng=np.random.default_rng(982+seed)
    train_ids=json.loads((OUT/"usable.json").read_text())["train"]
    cases=[dict(np.load(DATA/"cubes"/(name+".npz"))) for name in train_ids]
    images=np.concatenate([c["ct"] for c in cases]);ref=np.concatenate([c["labels"] for c in cases])
    keep=np.flatnonzero((ref>0).mean((1,2,3))>.08)
    m=SheetTransformer().cuda().train()
    opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.01)
    counts=np.bincount(ref.ravel(),minlength=4)[1:]
    wt=torch.tensor((counts.mean()/counts)**.5,device="cuda",dtype=torch.float32)
    for step in range(steps):
        ids=rng.choice(keep,8)
        x=torch.from_numpy(images[ids]).cuda().float()[:,None]
        y=torch.from_numpy(ref[ids]).cuda().long()
        perm=rng.permutation(3)
        x=x.permute(0,1,*[int(k+2) for k in perm]);y=y.permute(0,*[int(k+1) for k in perm])
        axes=np.flatnonzero(rng.random(3)<.5)
        x=x.flip([int(k+2) for k in axes]);y=y.flip([int(k+1) for k in axes])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits,_=m(normalize(x))
        core=(slice(4,-4),)*3
        pred=logits[(slice(None),slice(None),*core)].float()
        truth=y[(slice(None),*core)]-1
        loss=F.cross_entropy(pred,truth,weight=wt,ignore_index=-1)
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),2)
        opt.param_groups[0]["lr"]=.0008*(.1+.9*(1+np.cos(np.pi*step/steps))/2)
        opt.step()
        if (step+1)%200==0:print(seed,step+1,float(loss.detach()),flush=True)
    state=OUT/f"surface_{seed}.pt"
    tmp=state.with_suffix(".partial")
    torch.save(m.state_dict(),tmp);tmp.replace(state)
    print("saved",seed,len(keep),counts.tolist(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int)
    p.add_argument("--steps",type=int,default=1200)
    a=p.parse_args()
    train(a.seed,a.steps)
