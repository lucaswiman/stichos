"""Evaluate ink inside papyrus and diagnose the class of padding outside the render."""
import json
import numpy as np
import torch
from sklearn.metrics import roc_curve,roc_auc_score
from scipy.ndimage import maximum_filter
from ink_generalization_data import DATA
from ink_generalization_model import crop,norm,tensor,volume
from ink_generalization_sites import read
from ink_generalization_score import grid,DY,DX,draws
from ink_multiclass import ARMS,OUT,reader

SEEDS=(38,81)


@torch.inference_mode()
def lattice(model,vol,points):
    outputs=[]
    for j in range(0,len(points),64):
        batch=norm(tensor([crop(vol,y,x) for y,x in points[j:j+64]]))
        views=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for rot in (0,2):
                f=model.fields(batch.rot90(rot,(-2,-1))).rot90(-rot,(-2,-1))
                if model.arm=="binary":
                    v=f[:,0:1].sigmoid()
                else:
                    p=model.log_probs(f).exp()
                    v=torch.stack((p[:,2],1-p[:,0]),dim=1)
                views.append(v[:,:,18:48:4,18:48:4])
        outputs.append(torch.stack(views).mean(0).cpu().numpy())
    return np.concatenate(outputs)


def recall(y,s):
    fpr,tpr,_=roc_curve(y,s)
    return float(np.interp(.10,fpr,tpr))


def evaluate(i):
    vol=volume(i)
    points=grid(i);y=points[:,0,None,None]+DY;x=points[:,1,None,None]+DX
    lab=read(i,"class")[y,x]
    neg=(lab==1)&read(i,"grooved")[y,x]
    ok=(lab==2)|neg
    info={"block":((y//256)*1000+x//256)[ok],"y":lab[ok]==2}
    mask=read(i,"mask")
    outside=(maximum_filter(mask,size=9)==0)[y,x]
    inside=lab>0
    reference={}
    for arm in ARMS:
        per_seed=[]
        for seed in SEEDS:
            path=DATA/str(i)/f"multiclass_{arm}_{seed}.npy"
            if not path.exists():
                np.save(path,lattice(reader(arm,seed),vol,points))
            per_seed.append(np.load(path))
        pred=np.mean(per_seed,axis=0)
        score=pred[:,0]
        record=dict(recall10=recall(info["y"],score[ok]),auc=float(roc_auc_score(info["y"],score[ok])),
                    seed_recall=[recall(info["y"],p[:,0][ok]) for p in per_seed],
                    pixel_count=int(ok.sum()))
        if arm=="binary":
            base=score[ok]
        else:
            record["difference_ci"]=draws(info,score[ok],base)
            record["material_auc"]=float(roc_auc_score(inside[inside|outside],pred[:,1][inside|outside]))
        reference[arm]=record
    ct=read(i,"28")[y,x]
    reference["outside_pixels"]=int(outside.sum())
    reference["fraction_outside_plane28_zero"]=float((ct[outside]==0).mean())
    return reference


if __name__=="__main__":
    torch.set_num_threads(2)
    results={i:evaluate(i) for i in (4,5)}
    (OUT/"scores.json").write_text(json.dumps(results,indent=2))
    print(results,flush=True)
