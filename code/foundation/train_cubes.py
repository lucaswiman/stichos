"""Native 3D volume pretraining and registered surface ink transfer on the shared manifest."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/foundation"
DATA = ROOT / "data/foundation_cubes"
ARMS = ("scratch", "cube", "displaced", "multihole", "shuffle", "same_scan_shuffle", "deposit", "deposit_shift")
WIDTH = 16


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv3d(2, WIDTH, 4, stride=4)
        self.layers = nn.ModuleList(nn.Sequential(nn.Conv3d(WIDTH, WIDTH, 3, padding=d, dilation=d),
                                    nn.GroupNorm(4,WIDTH), nn.GELU(), nn.Conv3d(WIDTH,WIDTH,1)) for d in (1,2))

    def forward(self, x, visible=None):
        if visible is None:
            visible = torch.ones_like(x)
        else:
            visible = visible.expand_as(x)
        dims = (2,3,4)
        n = visible.sum(dims, keepdim=True).clamp_min(1)
        mean = (x*visible).sum(dims, keepdim=True)/n
        sd = (((x-mean).square()*visible).sum(dims, keepdim=True)/n).clamp_min(9).sqrt()
        normal = ((x-mean)/sd).clamp(-6,6)
        f = self.patch(torch.cat((normal*visible,visible),dim=1).contiguous(memory_format=torch.channels_last_3d))
        for layer in self.layers:
            f = f + layer(f)
        return f


def reset(seed):
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def new_encoder(seed):
    reset(seed)
    return Encoder().cuda().to(memory_format=torch.channels_last_3d)


def atomic(path, writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        writer(f)
    Path(f.name).replace(path)


def write_json(path, data):
    atomic(path,lambda f:f.write(json.dumps(data,indent=2,allow_nan=False).encode()))


def load_corpus():
    counts=json.loads((OUT/"cube_inventory.json").read_text())
    blocks, owners, splits = [],[],[]
    for name,n,_ in counts:
        if not n:
            continue
        with np.load(DATA/"corpus"/(name+".npz")) as f:
            # First-seen chunk order was fixed by an object-specific RNG. No training
            # cuboid comes from either of the last two chunks in that same volume.
            keys=[tuple(k) for k in f["keys"]]
            hold=set(list(dict.fromkeys(keys))[-2:])
            if len(set(keys)-hold)<1:
                continue
            blocks.append(f["ct"])
            owners.extend([name]*len(keys))
            splits.extend([k in hold for k in keys])
    return torch.from_numpy(np.concatenate(blocks)).cuda(),np.array(owners),np.array(splits)


def hidden_mask(arm,rng):
    mask=np.zeros((12,12,12),np.uint8)
    if arm=="multihole":
        for oz in (0,6):
            for oy in (0,6):
                for ox in (0,6):
                    z,y,x=np.array([oz,oy,ox])+rng.integers(1,4,3)
                    mask[z:z+2,y:y+2,x:x+2]=1
    else:
        z,y,x=rng.integers(1,8,3) if arm=="displaced" else (4,4,4)
        mask[z:z+4,y:y+4,x:x+4]=1
    m=torch.as_tensor(mask,device="cuda",dtype=torch.bool)
    return m, m.repeat_interleave(4,0).repeat_interleave(4,1).repeat_interleave(4,2)[None,None]


def pack(x):
    b,_,z,y,w=x.shape
    return x.reshape(b,1,z//4,4,y//4,4,w//4,4).permute(0,1,3,5,7,2,4,6).reshape(b,64,z//4,y//4,w//4)


def normalized_target(x,visible):
    n=visible.sum().clamp_min(1)
    mu=(x*visible).sum((2,3,4),keepdim=True)/n
    sd=(((x-mu).square()*visible).sum((2,3,4),keepdim=True)/n).clamp_min(9).sqrt()
    return ((x-mu)/sd).clamp(-6,6)


def objective(encoder, decoder, x, arm, rng, paired_target=None, wrong_context=None):
    if arm.startswith("deposit"):
        y=paired_target.float()/255
        pred=decoder(encoder(x.float()))
        # Preserve the distribution of deposits along depth. Missing chunks never enter this set.
        # 4³ teacher mean is a soft occupancy target; balance rare deposits within a batch.
        tgt=F.avg_pool3d(y,4)
        weight=1+8*tgt
        return (F.binary_cross_entropy_with_logits(pred.float(),tgt,reduction="none")*weight).mean()
    tokens, hole=hidden_mask(arm,rng)
    visible=(~hole).float()
    x=x.float()
    inp=wrong_context.float() if wrong_context is not None else x.roll(1,0) if arm=="shuffle" else x
    target=pack(normalized_target(x,visible))
    pred=decoder(encoder(inp,visible)).float()
    p,t=pred[:,:,tokens],target[:,:,tokens]
    return F.smooth_l1_loss(p,t)+.5*F.smooth_l1_loss(p-p.mean(1,keepdim=True),t-t.mean(1,keepdim=True))


def sample_ids(sets, rng, n):
    return [rng.choice(sets[k]) for k in rng.integers(len(sets),size=n)]


def cube_pretrain(arm,seed,steps,batch,volume,owners,held,folder):
    net=new_encoder(seed)
    file=folder/f"{arm}_{seed}_ssl.pt"
    if file.exists():
        s=torch.load(file,weights_only=True);net.load_state_dict(s["enc"])
        return net,s["seconds"]
    if arm=="scratch":
        return net,0.
    dec=nn.Conv3d(WIDTH,1 if arm.startswith("deposit") else 64,1).cuda()
    opt=torch.optim.AdamW([*net.parameters(),*dec.parameters()],lr=.001)
    by_owner={obj:np.flatnonzero((owners==obj)&~held) for obj in np.unique(owners)}
    trainsets=list(by_owner.values())
    rng=reset(721+seed)
    aux=None
    if arm.startswith("deposit"):
        with np.load(DATA/"deposits.npz") as f:
            volume=torch.from_numpy(f["ct"]).cuda()
            aux=torch.from_numpy(f["target"]).cuda()
            order=np.argsort(f["origins"][:,0],kind="stable")
        trainsets=[order[:int(len(order)*.8)]]
        heldids=order[int(len(order)*.8):]
    else:
        heldids=np.flatnonzero(held)
    history=[]
    torch.cuda.synchronize();start=time.monotonic()
    for i in range(steps):
        idx=sample_ids(trainsets,rng,batch)
        x=volume[idx,None]; lab=aux[idx,None] if aux is not None else None
        wrong=None
        if arm=="same_scan_shuffle":
            # Inputs have the same scan identity as their targets. The donor cube
            # is disjoint even if the two samples come from a common source chunk.
            other=[]
            for j in idx:
                pool=by_owner[owners[j]]
                other.append(rng.choice(pool[pool!=j]))
            wrong=volume[other,None]
        if arm=="deposit_shift":
            lab=lab.roll(1,0)
        # Cubic symmetries on the native-volume pretext. Ink transfer retains signed depth.
        perm=tuple(rng.permutation([2,3,4]).tolist())
        x=x.permute(0,1,*perm)
        if wrong is not None:
            wrong=wrong.permute(0,1,*perm)
        if lab is not None:
            lab=lab.permute(0,1,*perm)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=objective(net,dec,x,arm,rng,lab,wrong)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i in (0,199,steps-1):
            history.append([i+1,float(loss.detach())])
    torch.cuda.synchronize(); seconds=time.monotonic()-start
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        losses=[]
        for ids in np.array_split(heldids,max(1,(len(heldids)+batch-1)//batch)):
            # Held-out bags can contain a single item; the shuffle control is scored
            # on intact validation contexts just like the other pretrained encoders.
            valarm="cube" if arm in ("shuffle","same_scan_shuffle") else "deposit" if arm=="deposit_shift" else arm
            loss=objective(net,dec,volume[ids,None],valarm,rng,aux[ids,None] if aux is not None else None)
            losses.append((len(ids),float(loss)))
    val=float(np.average([l for _,l in losses],weights=[n for n,_ in losses]))
    atomic(file,lambda f:torch.save(dict(enc=net.state_dict(),seconds=seconds),f))
    write_json(file.with_suffix(".json"),dict(arm=arm,seed=seed,steps=steps,batch=batch,seconds=seconds,
                train_loss=history,validation_loss=val,validation_cubes=len(heldids)))
    print("pretrain",arm,seed,round(seconds,1),round(val,4),flush=True)
    return net,seconds


def load_transfer(data_root=OUT):
    manifest=json.loads((data_root/"manifest.json").read_text())
    def read(k):
        return torch.from_numpy(np.load(data_root/(k+".npy"))).cuda()
    return manifest,{f"{k}_ct":read(k+"_ct").permute(0,3,1,2)[:,None] for k in ("train","eval")} | {
        f"{k}_label":read(k+"_label") for k in ("train","eval")}


def ink_logits(net,head,x):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        f=net(x.float())
        p=head(f.flatten(1,2))
        return F.interpolate(p.float(),size=x.shape[-2:],mode="bilinear",align_corners=False)[:,0]


def transfer(net, arm, seed, low, frozen, steps, batch, m, data, folder):
    budget="low" if low else "full"
    kind="probe" if frozen else "tune"
    tag=f"{arm}_{seed}_{budget}_{kind}"
    dest=folder/(tag+".json")
    if dest.exists():
        return
    net=deepcopy(net).requires_grad_(not frozen)
    rng=reset(3022+seed)
    head=nn.Conv2d(WIDTH*4,1,1).cuda()
    ids=np.array([i for i,r in enumerate(m["train"]) if not low or r["low"]])
    opt=torch.optim.AdamW([*head.parameters(),*net.parameters()],lr=.001)
    for i in range(steps):
        ix=rng.choice(ids,batch)
        x=data["train_ct"][ix]; y=data["train_label"][ix]
        if i%2:
            x,y=x.flip(-1),y.flip(-1)
        pred=ink_logits(net,head,x)
        loss=(F.binary_cross_entropy_with_logits(pred,(y==2).float(),reduction="none")*(y!=0)).sum()/(y!=0).sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.inference_mode():
        p=torch.cat([ink_logits(net,head,x)[:,32:96,32:96].cpu() for x in data["eval_ct"].split(16)]).numpy()
    labels=data["eval_label"][:,32:96,32:96].cpu().numpy()
    scores={}
    for obj in sorted({r["object"] for r in m["eval"]}):
        rows=np.array([r["object"]==obj for r in m["eval"]])
        target=labels[rows];mask=target>0
        y=target[mask]==2
        scores[obj]=dict(ap=float(average_precision_score(y,p[rows][mask])),
                         auc=float(roc_auc_score(y,p[rows][mask])),prevalence=float(y.mean()),n=int(mask.sum()))
    atomic(folder/(tag+"_scores.npy"),lambda f:np.save(f,p))
    write_json(dest,dict(arm=arm,seed=seed,low=low,frozen=frozen,steps=steps,batch=batch,metrics=scores))
    print("transfer",tag,[round(s["ap"],4) for s in scores.values()],flush=True)


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    folder=OUT/f"volume_{args.pretrain}_{args.transfer}"
    folder.mkdir(parents=True,exist_ok=True)
    m,data=load_transfer()
    volume,owners,held=load_corpus()
    fingerprint=hashlib.sha256((OUT/"manifest.json").read_bytes()).hexdigest()
    cfg=dict(transfer_manifest_sha256=fingerprint,training_cubes=dict(Counter(owners[~held])),
             holdout_cubes=dict(Counter(owners[held])),batch=args.batch)
    path=folder/"data.json"
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError("Data differs from cached run")
    write_json(path,cfg)
    for seed in args.seeds:
        for arm in args.arms:
            net,_=cube_pretrain(arm,seed,args.pretrain,args.batch,volume,owners,held,folder)
            for low in (True,False):
                for frozen in (True,False):
                    transfer(net,arm,seed,low,frozen,args.transfer,args.batch,m,data,folder)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--pretrain",type=int,default=5000)
    p.add_argument("--transfer",type=int,default=400)
    p.add_argument("--batch",type=int,default=8)
    run(p.parse_args())
