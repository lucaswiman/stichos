"""Jointly retain manual sheet/gap supervision while fitting proofread writing-face annotations."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from raw_sheet_model import DATA,OUT,load_model,normalize


class WritingFace(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.sheet=load_model(seed)
        self.recto=nn.Conv3d(12,1,1).cuda()

    def forward(self,x):
        sheet,features=self.sheet(x)
        return sheet,self.recto(features),features


def load_recto(seed,adapt=False):
    m=WritingFace(seed)
    m.load_state_dict(torch.load(OUT/(("adapt_recto_" if adapt else "recto_")+str(seed)+".pt"),weights_only=True))
    return m.eval()


def samples(folder,names,key):
    data=[dict(np.load(DATA/folder/(n+".npz"))) for n in names]
    x=np.concatenate([v["ct"] for v in data]);y=np.concatenate([v[key] for v in data])
    keep=(x>0).mean((1,2,3))>.5
    if key=="labels":keep&=(y>0).mean((1,2,3))>.08
    return x[keep],y[keep]


def train(seed,steps,adapt=False,on_step=None,output=None):
    torch.set_num_threads(2);torch.manual_seed(seed+141);rng=np.random.default_rng(seed+141)
    split=json.loads((OUT/("adapt_recto_split.json" if adapt else "recto_split.json")).read_text())
    geometry=json.loads((OUT/"usable.json").read_text())
    sx,sy=samples("cubes",geometry["train"],"labels")
    recto={s:samples("recto",[p for p in split["train"] if p.startswith(s+"_")],"recto") for s in (("s1","s4","s5") if adapt else ("s4","s5"))}
    model=(load_recto(seed) if adapt else WritingFace(seed)).train();opt=torch.optim.AdamW(model.parameters(),lr=.00035)
    count=np.bincount(sy.ravel(),minlength=4)[1:]
    wt=torch.tensor((count.mean()/count)**.5,device="cuda",dtype=torch.float32)
    core=(slice(4,-4),)*3
    if on_step is not None:
        on_step(0, model, None)
    for step in range(steps):
        idx=rng.integers(len(sx),size=4);batch=[sx[idx]];truth=[sy[idx]]
        for rx,ry in recto.values():
            idx=rng.integers(len(rx),size=2);batch.append(rx[idx]);truth.append(ry[idx].astype("uint8"))
        x=torch.from_numpy(np.concatenate(batch)).cuda().float()[:,None]
        y=torch.from_numpy(np.concatenate(truth)).cuda().long()
        perm=rng.permutation(3)
        x=x.permute(0,1,*[int(k+2) for k in perm]);y=y.permute(0,*[int(k+1) for k in perm])
        axes=np.flatnonzero(rng.random(3)<.5)
        x=x.flip([int(k+2) for k in axes]);y=y.flip([int(k+1) for k in axes])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            gl,rl,_=model(normalize(x))
        mat=gl[(slice(0,4),slice(None),*core)].float()
        ygeo=y[(slice(0,4),*core)]-1
        logits=rl[(slice(4,None),0,*core)].float()
        ref=y[(slice(4,None),*core)].float()
        bce=F.binary_cross_entropy_with_logits(logits,ref,pos_weight=logits.new_tensor(2.))
        p=logits.sigmoid();dice=1-(2*(p*ref).sum()+1)/(p.sum()+ref.sum()+1)
        loss=F.cross_entropy(mat,ygeo,weight=wt,ignore_index=-1)+bce+.35*dice
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2)
        opt.param_groups[0]["lr"]=.00035*(.1+.9*(1+np.cos(step*np.pi/steps))/2)
        opt.step()
        if on_step is not None:
            on_step(step+1, model, loss.detach())
        if (step+1)%300==0:print(seed,step+1,float(loss.detach()),flush=True)
    if output is None:
        output = OUT / (("adapt_recto_" if adapt else "recto_") + str(seed) + ".pt")
    torch.save(model.state_dict(), output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int);p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--target-geometry",action="store_true")
    args=p.parse_args()
    train(args.seed,args.steps,args.target_geometry)
