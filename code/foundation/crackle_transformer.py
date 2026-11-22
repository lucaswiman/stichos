"""Donor-adapted CT-only center probability from a 1 mm or 0.23 mm field."""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from crackle_transformer_data import DATA, WIDTH
from crackle_transformer_ssl import FOUNDATION, RUN, SEEDS
from seen_scroll_ink import _calibrate
from train_cubes import atomic, write_json
from transformer_model import DIM, VolumeTransformer, patchify, position_grid
from transformer_transfer import normalize_ct

ARMS = {"wide": ("seven",104), "narrow": ("seven",24),
        "no_paris": ("six",104), "random": ("random",104)}
STEPS = 800


class CenterReader(nn.Module):
    """Predict an 8 by 8 core from a measured, depth-first CT crop."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.encoder = VolumeTransformer()
        self.head = nn.Sequential(nn.LayerNorm(2*DIM),nn.Linear(2*DIM,96),nn.GELU(),nn.Linear(96,64))
        n = width//8
        mid = (n//2)*n+n//2
        self.register_buffer("center",torch.tensor([mid,mid+n*n]),persistent=False)

    def prefix(self, ct):
        offset = (ct.shape[-1]-self.width)//2
        if offset<0 or ct.shape[-1]!=ct.shape[-2] or ct.shape[1:3]!=(1,16):
            raise ValueError("Expected a square crop with 16 measured planes")
        x = normalize_ct(ct[...,offset:offset+self.width,offset:offset+self.width])
        n = self.width//8
        p = position_grid((2,n,n),DIM,x.device)
        tokens = self.encoder.embed(patchify(x))
        return self.encoder.blocks[:-1](tokens+p.to(tokens.dtype))

    def read_core(self, x):
        # The last block has no later token mixing. Querying the two central
        # tokens is equivalent to running the full block and slicing its output.
        block=self.encoder.blocks[-1]
        b,n,d=x.shape
        qkv=block.qkv(block.attn_norm(x)).reshape(b,n,3,block.heads,d//block.heads)
        q,k,v=qkv.permute(2,0,3,1,4).unbind()
        mixed=F.scaled_dot_product_attention(q[:,:,self.center],k,v)
        core=x[:,self.center]+block.project(mixed.transpose(1,2).reshape(b,2,d))
        core=core+block.mlp(block.mlp_norm(core))
        return self.head(self.encoder.norm(core).flatten(1)).reshape(b,8,8).float()

    def forward(self, ct):
        return self.read_core(self.prefix(ct))


def as_ct(a):
    return torch.from_numpy(np.require(a,requirements=["C","W"])).permute(0,3,1,2)[:,None].cuda()


def fresh(arm,seed):
    family,width=ARMS[arm]
    torch.manual_seed(seed)
    model=CenterReader(width).cuda()
    if family!="random":
        path=(RUN/"seven_scrolls" if family=="seven" else FOUNDATION/"transformer_run")/f"outpaint_{seed}_ssl.pt"
        model.encoder.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["encoder"])
    model.encoder.requires_grad_(False)
    model.encoder.blocks[-1].requires_grad_(True)
    model.encoder.norm.requires_grad_(True)
    return model


@torch.no_grad()
def prefix_cache(model, x, flipped):
    parts=[]
    for i in range(0,len(x),32):
        ct=as_ct(x[i:i+32])
        if flipped:
            ct=ct.flip((-2,-1))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            parts.append(model.prefix(ct))
    return torch.cat(parts)


def fit(arm,seed):
    folder=RUN/arm
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f"seed{seed}.pt"
    record=folder/f"seed{seed}.json"
    if path.is_file() and record.is_file() and json.loads(record.read_text()).get("format")==2:
        return
    x=np.load(DATA/"train.npy",mmap_mode="r")
    y=np.load(DATA/"labels.npy")
    rows=json.loads((DATA/"donors.json").read_text())
    owner=np.array([r[0] for r in rows])
    adapt=np.array([r[1]=="adapt" for r in rows])
    known=(y!=0).sum((1,2))
    major=(2*(y==2).sum((1,2))>=known).astype(int)
    pools=[np.flatnonzero(adapt&(owner==obj)&(major==label)&(known>=8))
           for obj in sorted(set(owner)) for label in (0,1)]
    assert all(map(len,pools))
    y=torch.from_numpy(y).cuda()
    ys=torch.cat([y,y.flip((-2,-1))])
    model=fresh(arm,seed)
    features=torch.cat([prefix_cache(model,x,flip) for flip in (False,True)])
    opt=torch.optim.AdamW([
        {"params":[*model.encoder.blocks[-1].parameters(),*model.encoder.norm.parameters()],"lr":5e-5},
        {"params":model.head.parameters(),"lr":5e-4}],weight_decay=.03,fused=True)
    rng=np.random.default_rng(6123+seed)
    model.train()
    history=[]
    for step in range(STEPS):
        indices=np.concatenate([rng.choice(p,3) for p in pools])
        indices+=rng.integers(0,2,len(indices))*len(rows)
        target=ys[indices]
        factor=min(1,(step+1)/40)*(.1+.9*(1+np.cos(np.pi*step/STEPS))/2)
        for g,lr in zip(opt.param_groups,(5e-5,5e-4)):
            g["lr"]=lr*factor
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model.read_core(features[indices])
        losses=F.binary_cross_entropy_with_logits(logits,(target==2).float(),reduction="none")
        loss=((losses*(target>0)).sum((1,2))/(target>0).sum((1,2)).clamp_min(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
        if (step+1)%200==0:
            history.append(float(loss.detach()))
    ix=np.flatnonzero(~adapt)
    model.eval()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        pred=torch.cat([model.read_core(features[batch]) for batch in np.array_split(ix,max(1,len(ix)//32))]).cpu().numpy()
    target=y[ix].cpu().numpy();keep=target!=0
    cal=_calibrate(pred[keep],target[keep]==2,len(ix))
    cal["cohort"]="held-out donor marks in central 8 by 8 cores"
    cal_auc={}
    for obj in sorted(set(owner)):
        k=keep&(owner[ix]==obj)[:,None,None]
        cal_auc[obj]=float(roc_auc_score(target[k]==2,pred[k]))
    metadata=dict(format=2,arm=arm,seed=seed,width=model.width,steps=STEPS,loss=history,donor_auc=cal_auc,
                  pools=list(map(len,pools)),calibration=cal,
                  total_parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    atomic(path,lambda f:torch.save(model.state_dict(),f))
    write_json(record,metadata)
    print("fitted",arm,seed,cal_auc,flush=True)


def load_reader(arm,seed):
    state=torch.load(RUN/arm/f"seed{seed}.pt",weights_only=True,map_location="cpu")
    metadata=json.loads((RUN/arm/f"seed{seed}.json").read_text())
    reader=CenterReader(metadata["width"]).cuda().eval()
    reader.load_state_dict(state)
    return reader,metadata["calibration"]


@torch.inference_mode()
def predict(arm,seed):
    rows=json.loads((DATA/"test.json").read_text())
    x=np.load(DATA/"test.npy",mmap_mode="r")
    masks=np.load(DATA/"masks.npy",mmap_mode="r")
    model,cal=load_reader(arm,seed)
    outputs={k:[] for k in ("raw","interior","shuffle")}
    rng=np.random.default_rng(8964)
    for begin in range(0,len(rows),8):
        a=np.array(x[begin:begin+8])
        n=len(a)
        m=np.array(masks[begin:begin+n])
        original=as_ct(a.reshape(-1,WIDTH,WIDTH,16)).float()
        width=model.width
        off=(WIDTH-width)//2
        original=original[...,off:off+width,off:off+width]
        mask=torch.from_numpy(m[:,off:off+width,off:off+width].copy()).cuda().repeat_interleave(3,0)[:,None,None]
        means=(original*mask).sum((-2,-1),keepdim=True)/mask.sum((-2,-1),keepdim=True).clamp_min(1)
        perm=np.stack([rng.permutation(width*width) for _ in range(n)])
        take=torch.from_numpy(perm).cuda().repeat_interleave(3,0)[:,None,None].expand(-1,1,16,-1)
        shuffled=original.flatten(-2).gather(-1,take).reshape_as(original)
        for key,ct in (("raw",original),("interior",torch.where(mask,original,means)),("shuffle",shuffled)):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(ct)[:,3:6,3:6]
            probs=torch.sigmoid(logits*cal["slope"]+cal["intercept"]).mean((1,2))
            outputs[key].append(probs.cpu().numpy().reshape(n,3))
    folder=RUN/arm
    atomic(folder/f"scores{seed}.npz",lambda f:np.savez_compressed(f,**{k:np.concatenate(v) for k,v in outputs.items()}))
    print("scored",arm,seed,len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    for arm in args.arms:
        for seed in args.seeds:
            fit(arm,seed)
            predict(arm,seed)
