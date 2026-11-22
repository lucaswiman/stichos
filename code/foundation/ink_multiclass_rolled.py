"""Evaluate the material ablation on the existing unopened Paris 4 ink/groove pairs."""
import json
import cv2
import numpy as np
import torch
from crackle_transformer_evaluate import summary
from ink_generalization_data import ROOT
from ink_generalization_model import norm,tensor
from ink_multiclass import ARMS,OUT,reader
from ink_multiclass_score import SEEDS


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    folder=ROOT/"data/crackle/transformer"
    rows=json.loads((folder/"test.json").read_text())
    slabs=np.load(folder/"test.npy",mmap_mode="r")
    ids=[j for j,r in enumerate(rows) if r["name"].startswith("pilot")]
    groups=[rows[j]["name"] for j in ids]
    # The cached 104-square windows are centered on the same marked Paris 4 sites.
    offset=(np.arange(64,dtype="float32")-32)/1.2 + slabs.shape[2]//2
    xx,yy=np.meshgrid(offset,offset)
    patches=[cv2.remap(p[:,:,2:14],xx,yy,cv2.INTER_LINEAR).transpose(2,0,1) for j in ids for p in slabs[j]]
    result={}
    for arm in ARMS:
        models=[reader(arm,seed) for seed in SEEDS]
        scores=[]
        for j in range(0,len(patches),48):
            v=norm(tensor(patches[j:j+48]))
            views=[]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                for m in models:
                    for k in (0,2):
                        p=m(v.rot90(k,(-2,-1))).rot90(-k,(-2,-1)).float().sigmoid()
                        views.append(p[:,31:34,31:34].mean((1,2)))
            scores.extend(torch.stack(views).mean(0).cpu().numpy())
        s=np.array(scores).reshape(-1,3)
        delta=s[:,0]-s[:,2]
        wins=(delta>0)+.5*(delta==0)
        result[arm]=summary(wins,groups)
    (OUT/"rolled.json").write_text(json.dumps(result,indent=2))
    print({k:v["mean"] for k,v in result.items()},flush=True)


if __name__=="__main__":main()
