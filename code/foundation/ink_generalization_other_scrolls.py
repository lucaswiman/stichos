"""Independent roll transfer diagnostics. Use CT and the two frozen detector scores."""
import json
import cv2
import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from ink_generalization_data import ROOT,RUN
from ink_generalization_model import load, norm, tensor
from original_crackle_model import load as crackle_model,scan


@torch.inference_mode()
def main():
    torch.set_num_threads(2);cv2.setNumThreads(2)
    base=ROOT/"outputs/foundation"
    vv=np.load(base/"eval_ct.npy",mmap_mode="r")
    labs=np.load(base/"eval_label.npy",mmap_mode="r")
    rows=json.loads((base/"manifest.json").read_text())["eval"]
    m=load(json.loads((RUN/"locked.json").read_text())["primary"]).eval()
    readers=[crackle_model(j) for j in (0,1)]
    result={}
    for i,slab in enumerate(vv):
        plane=slab[:,:,7]
        p=sum(scan(b,plane) for b in readers)*.5
        crops=[slab[y-32:y+32,x-32:x+32,2:14].transpose(2,0,1)
               for y in (48,80) for x in (48,80)]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            x=norm(tensor(crops))
            pred=sum(m(x.rot90(k,(-2,-1))).rot90(-k,(-2,-1)).float().sigmoid() for k in (0,2))*.5
        pred=pred[:,16:48:2,16:48:2].cpu().numpy()
        s=p[32:96:2,32:96:2]
        y=labs[i,32:96:2,32:96:2]
        z=pred.reshape(2,2,16,16).transpose(0,2,1,3).reshape(32,32)
        result.setdefault(rows[i]["object"],[]).append((s,z,y))
    out={}
    for obj,ls in result.items():
        s,z,y=(np.stack(k) for k in zip(*ls))
        # Scores ranked over all central pixels (including unlabeled) per specimen.
        # Equal weights prespecified for this diagnostic and never fitted on targets.
        ss=rankdata(s).reshape(s.shape)/s.size;zz=rankdata(z).reshape(z.shape)/z.size
        out[obj]={}
        for tag,p in (("crackle",ss),("3d",zz),("equal_ranks",(ss+zz)*.5)):
            scores=[roc_auc_score(a[a>0]==2,b[a>0]) for a,b in zip(y,p) if (a==2).sum()>=4 and (a==1).sum()>=4]
            out[obj][tag]=dict(auc=float(roc_auc_score(y[y>0]==2,p[y>0])),within=float(np.mean(scores)),
                               within_ci=np.quantile(np.random.default_rng(476).choice(scores,(1500,len(scores))).mean(1),[.025,.975]).tolist(),
                               tiles=len(scores))
    (RUN/"other_scroll_checks.json").write_text(json.dumps(out,indent=2));print(out,flush=True)


if __name__=="__main__":main()
