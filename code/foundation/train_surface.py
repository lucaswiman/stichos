"""Run paired surface pretraining and donor ink transfer on the locked manifest."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F


OUT = Path(__file__).resolve().parents[2] / "outputs/foundation"
ARMS = ("scratch", "coarse", "centre", "outpaint", "matched")


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(16, 24, 4, 4)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=d, dilation=d), nn.GroupNorm(4,24),
            nn.GELU(), nn.Conv2d(24,24,1)) for d in (1,2,4,8))

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = x + block(x)
        return x


def base_input(x):
    return (x.float().clamp(max=200)-100)/45


def norm_observed(x):
    m = x.mean((1,2,3),keepdim=True)
    return (x-m)/x.std((1,2,3),keepdim=True).clamp_min(.15)


def regions(arm):
    coord = torch.arange(128,device="cuda") - 63.5
    dist = torch.maximum(coord[:,None].abs(),coord[None,:].abs())
    if arm == "outpaint":
        visible = dist < 24
        score = (dist >= 28) & (dist < 44)
        # Score 4096 of the 4608 eligible ring pixels, evenly across its support.
        ids = score.flatten().nonzero().flatten()
        score = torch.zeros_like(score).flatten()
        score[ids[(torch.arange(4096,device="cuda")*len(ids))//4096]]=True
        score=score.view(128,128)
    else:
        visible, score = dist >= 36, dist < 32
    return visible[None,None],score[None,None]


def load_data():
    m=json.loads((OUT/"manifest.json").read_text())
    data={}
    for k in ("train_ct","eval_ct","ssl_ct","train_label","eval_label"):
        a=torch.from_numpy(np.load(OUT/(k+".npy"))).cuda()
        data[k] = a.permute(0,3,1,2) if k.endswith("ct") else a
    return m,data


def pretrain(arm, seed, steps, data, folder):
    torch.manual_seed(seed)
    enc=Encoder().cuda()
    if arm in ("scratch","matched"):
        return enc,0.
    ckpt=folder/f"ssl_{arm}_{seed}.pt"
    if ckpt.exists():
        blob=torch.load(ckpt,weights_only=True)
        enc.load_state_dict(blob["enc"])
        return enc,blob["seconds"]
    # A common head keeps the encoder and optimizer parameter count identical.
    head=nn.Conv2d(24,16,1).cuda()
    opt=torch.optim.AdamW([*enc.parameters(),*head.parameters()],lr=.001)
    vis,score=regions(arm)
    g=torch.Generator(device="cuda").manual_seed(9923+seed)
    torch.cuda.synchronize()
    start=time.monotonic()
    for step in range(steps):
        ix=torch.randint(len(data["ssl_ct"]),(16,),generator=g,device="cuda")
        x=base_input(data["ssl_ct"][ix])
        mean=(x*vis).sum((1,2,3),keepdim=True)/(vis.sum()*16)
        std=(((x-mean).square()*vis).sum((1,2,3),keepdim=True)/(vis.sum()*16)).sqrt().clamp_min(.15)
        x=(x-mean)/std
        f=enc(x*vis)
        pred=head(f)
        if arm=="coarse":
            target=(x*score).sum((-1,-2))/score.sum()
            target=target.reshape(-1,4,4).mean(-1)
            pred=pred[:,:,8:24,8:24].mean((-1,-2)).reshape(-1,4,4).mean(-1)
            loss=F.smooth_l1_loss(pred,target)
        else:
            target=F.avg_pool2d(x,4)
            residual=target-F.avg_pool2d(target,5,1,2,count_include_pad=False)
            approx=pred-F.avg_pool2d(pred,5,1,2,count_include_pad=False)
            weight=F.avg_pool2d(score.float(),4)
            loss=((F.smooth_l1_loss(pred,target,reduction="none")
                  +F.smooth_l1_loss(approx,residual,reduction="none"))*weight).sum()/(weight.sum()*16*len(ix))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (0,199) or (step+1)%1000==0:
            print("ssl",arm,seed,step+1,round(loss.item(),5),round(time.monotonic()-start,1),flush=True)
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    torch.save({"enc":enc.state_dict(),"seconds":seconds},ckpt)
    return enc,seconds


@torch.no_grad()
def evaluate(enc,head,data,m):
    outputs=[]
    for batch in data["eval_ct"].split(32):
        f=enc(norm_observed(base_input(batch)))
        y=F.interpolate(head(f),size=(128,128),mode="bilinear",align_corners=False)
        outputs.append(y[:,0,32:96,32:96].cpu().numpy())
    scores=np.concatenate(outputs)
    labels=data["eval_label"][:,32:96,32:96].cpu().numpy()
    by_object={}
    for obj in ("PHerc0841","PHerc1447"):
        ids=[i for i,r in enumerate(m["eval"]) if r["object"]==obj]
        lab=labels[ids]
        ok=lab!=0
        y=lab[ok]==2
        pr=scores[ids][ok]
        by_object[obj]=dict(ap=float(average_precision_score(y,pr)),
                            auc=float(roc_auc_score(y,pr)),prevalence=float(y.mean()),n=int(y.size))
    return by_object,scores


def transfer(enc,arm,seed,low,frozen,steps,extra_seconds,data,m,folder):
    tag=f"{arm}_{seed}_{'low' if low else 'full'}_{'probe' if frozen else 'tune'}"
    dest=folder/(tag+".json")
    if dest.exists():
        return
    torch.manual_seed(701+seed)
    head=nn.Conv2d(24,1,1).cuda()
    enc.requires_grad_(not frozen)
    opt=torch.optim.AdamW([*head.parameters(),*([] if frozen else enc.parameters())],lr=.001)
    ids=torch.tensor([i for i,r in enumerate(m["train"]) if r["low"] or not low],device="cuda")
    g=torch.Generator(device="cuda").manual_seed(1025+seed)
    torch.cuda.synchronize()
    started=time.monotonic()
    step=0
    until=0.
    while step<steps or (arm=="matched" and time.monotonic()<until):
        ix=ids[torch.randint(len(ids),(16,),generator=g,device="cuda")]
        x=norm_observed(base_input(data["train_ct"][ix]))
        y=data["train_label"][ix]
        if step%2:
            x,y=x.flip(-1),y.flip(-1)
        f=enc(x)
        pred=F.interpolate(head(f),size=(128,128),mode="bilinear",align_corners=False)[:,0]
        loss=(F.binary_cross_entropy_with_logits(pred,(y==2).float(),reduction="none")*(y!=0)).sum()/(y!=0).sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step+=1
        if step==steps:
            torch.cuda.synchronize()
            until=time.monotonic()+extra_seconds
        elif step%50==0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    secs=time.monotonic()-started
    metrics,scores=evaluate(enc,head,data,m)
    np.save(folder/(tag+"_scores.npy"),scores.astype(np.float32))
    torch.save({"encoder":enc.state_dict(),"head":head.state_dict()},folder/(tag+".pt"))
    rec=dict(arm=arm,seed=seed,low=low,frozen=frozen,steps=step,seconds=secs,metrics=metrics)
    dest.write_text(json.dumps(rec,indent=2))
    print(tag,step,round(secs,2),[round(v["ap"],4) for v in metrics.values()],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ssl-steps",type=int,default=5000)
    p.add_argument("--ink-steps",type=int,default=400)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    m,data=load_data()
    folder=OUT/f"surface_{args.ssl_steps}_{args.ink_steps}"
    folder.mkdir(exist_ok=True)
    signature=hashlib.sha256((OUT/"manifest.json").read_bytes()+Path(__file__).read_bytes()).hexdigest()
    stamp=folder/"signature"
    if stamp.exists() and stamp.read_text()!=signature:
        raise ValueError("Manifest or training code changed; use a new result directory")
    stamp.write_text(signature)
    for seed in args.seeds:
        for arm in args.arms:
            enc,secs=pretrain(arm,seed,args.ssl_steps,data,folder)
            initial={k:v.detach().clone() for k,v in enc.state_dict().items()}
            if arm=="matched":
                timings=[torch.load(f,weights_only=True)["seconds"] for f in folder.glob(f"ssl_*_{seed}.pt")]
                if not timings:
                    raise ValueError("Run pretrained controls before matched scratch.")
                secs=max(timings)
            for low in (True,False):
                for frozen in (False,True):
                    enc.load_state_dict(initial)
                    transfer(enc,arm,seed,low,frozen,args.ink_steps,secs if arm=="matched" else 0,
                             data,m,folder)

if __name__=="__main__":
    main()
