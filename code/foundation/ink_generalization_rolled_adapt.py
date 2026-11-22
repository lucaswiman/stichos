"""Train rolled-surface adaptations on two donors; select depth orientation on donor validation."""
import json
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F
from ink_generalization_data import ROOT,RUN
from ink_generalization_model import load,norm,reset,save,tensor

FOUNDATION=Path(os.environ.get("SCROLL_FOUNDATION_CACHE",ROOT/"outputs/foundation"))


@torch.inference_mode()
def evaluate(model,vv,ll,ids,rows,device="cuda"):
    scores=[];labels=[]
    model.eval()
    # Each 128-square donor tile contributes four nonoverlapping 32-square central outputs.
    for start in range(0,len(ids),16):
        batch=[];gold=[]
        for idx in ids[start:start+16]:
            for y,x in ((48,48),(48,80),(80,48),(80,80)):
                batch.append(vv[idx,y-32:y+32,x-32:x+32,2:14].transpose(2,0,1))
                gold.append(ll[idx,y-16:y+16:2,x-16:x+16:2])
        xx=norm(tensor(batch))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pp=model(xx)[:,16:48:2,16:48:2].float().sigmoid().cpu().numpy()
        scores.extend(pp.reshape(-1,1024));labels.extend(np.stack(gold).reshape(-1,1024))
    p=np.array(scores);y=np.array(labels)
    objects=np.array([rows[j]["object"] for j in ids])
    result={}
    for obj in sorted(set(objects)):
        keep=objects==obj
        q=y[keep];s=p[keep]
        mix=[roc_auc_score(lbl[lbl>0]==2,ss[lbl>0]) for lbl,ss in zip(q,s) if (lbl==2).sum()>=4 and (lbl==1).sum()>=4]
        result[obj]=dict(auc=float(roc_auc_score(q[q>0]==2,s[q>0])),within_tile=float(np.mean(mix)),tiles=len(mix))
    return result


def main():
    rng=reset(194)
    key=json.loads((RUN/"locked.json").read_text())["primary"]
    m=load(key)
    m.freeze_prefix()
    # Leave fine filters at their optical solution while learning signed-depth/render differences in the suffix.
    opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.00022)
    rows=json.loads((FOUNDATION/"manifest.json").read_text())
    split=json.loads((FOUNDATION/"seen_scroll_data/data.json").read_text())
    v=np.load(FOUNDATION/"train_ct.npy",mmap_mode="r")
    labs=np.load(FOUNDATION/"train_label.npy",mmap_mode="r")
    train=np.array(split["adapt_indices"])
    val=np.array(split["calibration_indices"])
    arms={key:evaluate(m,v,labs,val,rows["train"])}
    pools={}
    for obj in sorted({rows["train"][j]["object"] for j in train}):
        idx=[j for j in train if rows["train"][j]["object"]==obj]
        for lab in (1,2):
            sites=[]
            for j in idx:
                yy,xx=np.where(labs[j,32:97:4,32:97:4]==lab)
                sites.extend(zip([j]*len(yy),yy*4+32,xx*4+32))
            pools[obj,lab]=np.array(sites)
    for step in range(1,1201):
        m.train()
        batch=[];targets=[]
        for k,sites in pools.items():
            for j,y,x in sites[rng.integers(len(sites),size=6)]:
                a=v[j,y-32:y+32,x-32:x+32,2:14].transpose(2,0,1)
                b=labs[j,y-16:y+16,x-16:x+16]
                rot=rng.integers(4)
                batch.append(np.rot90(a,rot,axes=(-2,-1)));targets.append(np.rot90(b,rot))
        xx=norm(tensor(batch));y=tensor(targets)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p=m(xx)[:,16:48,16:48].float()
            loss=F.binary_cross_entropy_with_logits(p[y>0],(y[y>0]==2).float())
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if step in (200,600,1200):
            tag=f"rolled_194_{step}"
            save(m,tag,dict(donors=sorted({k[0] for k in pools}),steps=step))
            arms[tag]=evaluate(m,v,labs,val,rows["train"])
            print(tag,arms[tag],flush=True)
    primary=max(arms,key=lambda k:np.mean([v["within_tile"] for v in arms[k].values()]))
    decision=dict(primary=primary,donor_scores=arms,selection="mean donor within-tile AUROC",
                  parent=key)
    (RUN/"rolled_donor_lock.json").write_text(json.dumps(decision,indent=2))
    v=np.load(FOUNDATION/"eval_ct.npy",mmap_mode="r");labs=np.load(FOUNDATION/"eval_label.npy",mmap_mode="r")
    comparison={k:evaluate(load(k),v,labs,np.arange(len(v)),rows["eval"]) for k in set([key,primary])}
    (RUN/"rolled_other_targets.json").write_text(json.dumps(comparison,indent=2))
    print(comparison,flush=True)


if __name__=="__main__":main()
