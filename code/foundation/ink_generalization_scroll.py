"""Compare the locked readers on 409 existing held-out Paris 4 matched sites."""
import json
import sys
import cv2
import numpy as np
import torch
from ink_generalization_data import ROOT, RUN
from ink_generalization_model import load,norm,tensor
from original_crackle_model import load as load_crackle,scan
from crackle_transformer_evaluate import summary

@torch.inference_mode()
def main(extra=False):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    locked=json.loads((RUN/"locked.json").read_text())
    tags=[json.loads((RUN/"rolled_donor_lock.json").read_text())["primary"]] if extra else list(locked["thresholds"])
    models={k:load(k).eval() for k in tags if k!="crackle"}
    crackle=[load_crackle(j) for j in (0,1)] if "crackle" in tags else []
    rows=json.loads((ROOT/"data/crackle/transformer/test.json").read_text())
    result={tag:[] for tag in tags}
    regions=[]
    for name in sorted({r["name"] for r in rows if r["name"].startswith("pilot")}):
        rr=[r for r in rows if r["name"]==name]
        centers=np.array([r["yx"] for r in rr])
        regions.extend([name]*len(rr))
        v=np.load(ROOT/"outputs/scorer_loss"/name/"s1_ds4_16pl.npy",mmap_mode="r")
        if crackle:
            image=cv2.resize(v[:,:,7],None,fx=1.2,fy=1.2,interpolation=cv2.INTER_CUBIC)
            p=sum(scan(m,image) for m in crackle)*.5
            coords=np.rint((centers+.5)*1.2-.5).astype(int)
            scores=p[coords[:,:,0],coords[:,:,1]]
            result["crackle"].extend(scores.tolist())
        for tag,m in models.items():
            centers3=centers.reshape(-1,2)
            scores=[]
            for start in range(0,len(centers3),32):
                patches=[]
                for y,x in centers3[start:start+32]:
                    # Center the 8 um working patch on the annotated 9.6 um grid.
                    offset=(np.arange(64,dtype="float32")-32)/1.2
                    xx,yy=np.meshgrid(x+offset,y+offset)
                    patch=cv2.remap(v[y-28:y+29,x-28:x+29,2:14],(xx-x+28).astype("float32"),(yy-y+28).astype("float32"),cv2.INTER_LINEAR)
                    patches.append(patch.transpose(2,0,1))
                inp=norm(tensor(patches))
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    pred=sum(m(inp.rot90(k,(-2,-1))).rot90(-k,(-2,-1)).float().sigmoid() for k in (0,2))*.5
                scores.extend(pred[:,31:34,31:34].mean((1,2)).cpu().tolist())
            result[tag].extend(np.array(scores).reshape(-1,3).tolist())
    def wins(s,j):
        d=s[:,0]-s[:,j]
        return (d>0)+.5*(d==0)
    base=np.array(result["crackle"]) if crackle else None
    out={}
    for tag,p in result.items():
        a=np.array(p)
        out[tag]={}
        for j,k in [(1,"ordinary"),(2,"grooved")]:
            w=wins(a,j)
            out[tag][k]=summary(w,regions)
            if base is not None:
                out[tag][k]["difference_vs_crackle"]=summary(w-wins(base,j),regions)
    (RUN/("rolled_additional.json" if extra else "rolled.json")).write_text(json.dumps(out,indent=2))
    print({t:rec["grooved"]["mean"] for t,rec in out.items()},flush=True)


if __name__=="__main__":
    main("--donor-adapted" in sys.argv)
