"""Surface-normal 3D tokenization, masked CT pretraining and optical hard-pair adaptation."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ink_generalization_data import DATA, RUN, Z, ROOT

SIDE = 64
DONORS = (1, 2, 6)


def reset(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    return np.random.default_rng(seed)


def volume(i, aligned=False):
    prefix = "aligned" if aligned else ""
    return np.stack([np.load(DATA/str(i)/f"{prefix}{z:02}.npy",mmap_mode="r") for z in Z])


def crop(vol, y, x):
    return vol[...,y-32:y+32,x-32:x+32]


def tensor(x):
    return torch.from_numpy(np.stack(x).astype("float32")).cuda()


def norm(x):
    mu=x.mean((1,2,3),keepdim=True)
    return ((x-mu)/x.std((1,2,3),keepdim=True).clamp_min(.01)).clamp(-6,6)


def layer(a,b,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2),nn.GroupNorm(4,b),nn.GELU())


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv3d(1,12,(3,5,5),(3,2,2),(0,2,2)),nn.GroupNorm(3,12),nn.GELU())
        self.fine=layer(48,32)
        self.middle=layer(32,48,3,2)
        self.tokens=layer(48,96,3,2)
        self.position=nn.Parameter(torch.zeros(1,64,96))
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(96,4,256,dropout=0,batch_first=True,
                                   activation="gelu",norm_first=True) for _ in range(4)])
        self.merge=layer(96+48,48)
        self.decode=layer(48+32,32)
        self.reconstruct=nn.Conv2d(32,12,1)
        self.ink=nn.Conv2d(32,1,1)

    def decoded_features(self, x):
        f=self.fine(self.stem(x[:,None]).flatten(1,2))
        m=self.middle(f)
        tok=self.tokens(m).flatten(2).transpose(1,2)+self.position
        for block in self.blocks:
            tok=block(tok)
        deep=tok.transpose(1,2).reshape(-1,96,8,8)
        def combine(a,b):
            return torch.cat([F.interpolate(a,size=b.shape[-2:],mode="bilinear",align_corners=False),b],1)
        return self.decode(combine(self.merge(combine(deep,m)),f))

    def forward(self, x, ssl=False):
        h=self.decoded_features(x)
        if ssl:
            return self.reconstruct(h)
        return F.interpolate(self.ink(h),scale_factor=2,mode="bilinear",align_corners=False)[:,0]

    def freeze_prefix(self):
        for module in (self.stem,self.fine,self.middle,self.tokens,*self.blocks[:-1]):
            module.requires_grad_(False)
        self.position.requires_grad_(False)


def save(model,tag,meta):
    RUN.mkdir(parents=True,exist_ok=True)
    tmp=RUN/(tag+".partial")
    torch.save(model.state_dict(),tmp)
    tmp.replace(RUN/(tag+".pt"))
    (RUN/(tag+".json")).write_text(json.dumps(meta,indent=2))


def load(tag):
    m=Model().cuda()
    m.load_state_dict(torch.load(RUN/(tag+".pt"),weights_only=True))
    return m


def unlabeled(rng, steps, paris=False):
    foundation=Path(os.environ.get("SCROLL_FOUNDATION_CACHE",str(ROOT/"outputs/foundation")))
    bank=np.load(foundation/"ssl_ct.npy",mmap_mode="r")
    rows=json.loads((foundation/"manifest.json").read_text())["ssl"]
    groups={k:np.flatnonzero([r["object"]==k for r in rows]) for k in sorted(set(r["object"] for r in rows))}
    pools={}
    # Cache patches only. The optical test pixels lie below the top fifth and a guard.
    for i in (1,2,4,5,6):
        v=volume(i)
        h,w=v.shape[-2:]
        lim=h//5 if i in (4,5) else h
        pool=[]
        for _ in range(30000):
            y,x=rng.integers(32,lim-32),rng.integers(32,w-32)
            if i in DONORS and ((3*(y//256)+7*(x//256))%9<2 or min(y%256,x%256,255-y%256,255-x%256)<34):
                continue
            patch=crop(v,y,x)
            if (patch[6]>0).mean()>.97 and patch[6].std()>12:
                pool.append(patch.copy())
            if len(pool)==160:
                break
        if not pool:
            raise ValueError(f"No unlabeled foreground patches in fragment {i}")
        pools[i]=pool
    if paris:
        r7=np.load(ROOT/"outputs/scorer_loss/pilot_r7/s1_ds4_16pl.npy",mmap_mode="r")
        full=r7.transpose(2,0,1)[2:14]
        pp=[]
        for _ in range(4000):
            y,x=rng.integers(384,np.array(r7.shape[:2])-384)
            patch=crop(full,y,x)
            if (patch[6]>0).mean()>.98:
                pp.append(patch.copy())
            if len(pp)==160:break
        pools["Paris4_r7"]=pp
    keys=[*groups,*pools]
    counts={str(k):0 for k in keys}
    for _ in range(steps):
        batch=[]
        for idx in rng.integers(len(keys),size=24):
            k=keys[idx]
            counts[str(k)]+=1
            if k in groups:
                slab=bank[rng.choice(groups[k])]
                y,x=rng.integers(32,97,size=2)
                patch=crop(slab.transpose(2,0,1)[2:14],y,x)
            else:
                patch=pools[k][rng.integers(len(pools[k]))]
            batch.append(np.rot90(patch,int(rng.integers(4)),axes=(-2,-1)))
        yield norm(tensor(batch)),counts


def pretrain(seed,steps,paris=False):
    rng=reset(seed)
    m=load("ssl") if paris else Model().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.00065)
    for step,(x,counts) in enumerate(unlabeled(rng,steps,paris),1):
        target=F.avg_pool2d(x,2)
        tiles=F.interpolate((torch.rand(len(x),1,8,8,device=x.device)<.30).float(),scale_factor=8)
        planes=(torch.rand(len(x),12,1,1,device=x.device)<.20).float()
        hide=torch.maximum(tiles,planes)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=m(x*(1-hide)+.1*torch.randn_like(x)*(1-hide),True)
        err=F.smooth_l1_loss(out.float(),target,reduction="none")
        mask=F.avg_pool2d(hide,2)
        loss=(err*mask).sum()/mask.sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%200==0: print("ssl",step,float(loss.detach()),flush=True)
    save(m,"ssl_paris" if paris else "ssl",dict(steps=steps,draws=counts,seed=seed))


def adapt(arm,seed,steps):
    rng=reset(seed)
    m=load("ssl_paris" if "paris" in arm else "ssl") if arm!="scratch" else Model().cuda()
    if arm.startswith("frozen"):
        m.freeze_prefix()
        if arm=="frozen_stem_paris":
            # Keep the first three attention blocks fixed while letting measured depth and fine filters adapt.
            for layer0 in (m.stem,m.fine,m.middle,m.tokens):
                layer0.requires_grad_(True)
    m.reconstruct.requires_grad_(False)
    inputs={i:volume(i) for i in DONORS}
    refs={i:np.load(DATA/str(i)/"class.npy",mmap_mode="r") for i in DONORS}
    pairs={i:dict(np.load(DATA/str(i)/"pairs.npz")) for i in DONORS}
    hard={i:np.flatnonzero(v["hard"]) for i,v in pairs.items()}
    second=volume(60,True) if (DATA/"60"/"aligned14.npy").exists() else None
    lr=.00035 if arm.startswith("tune") else .0008
    opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=lr,weight_decay=.015)
    trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)
    for step in range(1,steps+1):
        batch=[];labels=[];repeat=[];repeat_ids=[]
        for i in rng.choice(DONORS,12):
            a=pairs[i]
            j=rng.choice(hard[i]) if rng.random()<.60 else rng.integers(len(a["ink"]))
            for kind in ("ink","bare"):
                y,x=a[kind][j]
                k=int(rng.integers(4));flip=rng.random()<.5
                offset=rng.choice([-1,0,0,0,1])
                z=np.clip(np.arange(12)+offset,0,11)
                def augment(v):
                    out=np.rot90(v,k,axes=(-2,-1))
                    return out[...,::-1] if flip else out
                batch.append(augment(crop(inputs[i],y,x)[z]))
                labels.append(augment(crop(refs[i],y,x)))
                if second is not None and i==6:
                    alt=crop(second,y,x)[z]
                    if (alt==0).mean()<.01:
                        repeat_ids.append(len(batch)-1)
                        repeat.append(augment(alt))
        x=norm(tensor(batch))
        y=tensor(labels)[:,16:48,16:48]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=m(x)[:,16:48,16:48].float()
            bce=F.binary_cross_entropy_with_logits(pred,(y==2).float(),reduction="none")
            loss=(bce*(y>0)).sum()/(y>0).sum().clamp_min(1)
            c=pred[:,14:19,14:19].mean((1,2))
            loss=loss+.2*F.softplus(c[1::2]-c[::2]).mean()
            if repeat:
                v=m(norm(tensor(repeat)))[:,16:48,16:48].float()
                loss=loss+.15*F.smooth_l1_loss(v,pred[repeat_ids])
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.param_groups[0]["lr"]=lr*(.15+.85*(1+np.cos(step*np.pi/steps))/2)
        opt.step()
        if step%250==0 or step==steps:
            print(arm,seed,step,round(float(loss.detach()),4),flush=True)
        if step in (500,1250,steps):
            save(m,f"{arm}_{seed}_{step}",dict(seed=seed,steps=step,trainable=trainable,
                 total=sum(p.numel() for p in m.parameters()),repeat=second is not None,donors=list(DONORS)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["ssl","ssl_paris","frozen","frozen_paris","frozen_stem_paris","scratch","tune","tune_paris"])
    p.add_argument("--seed",type=int,default=38)
    p.add_argument("--steps",type=int,default=2200)
    a=p.parse_args()
    if a.arm.startswith("ssl"):pretrain(a.seed,a.steps,a.arm=="ssl_paris")
    else:adapt(a.arm,a.seed,a.steps)
