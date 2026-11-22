"""Check if overlapping inference also changes on-material ink discrimination."""
import json
import numpy as np
import torch
from ink_generalization_score import grid,DY,DX,OFF,draws
from ink_generalization_sites import read
from ink_generalization_model import volume,crop,norm,tensor
from ink_generalization_data import DATA
from ink_multiclass import OUT,reader
from ink_multiclass_score import recall,SEEDS


@torch.inference_mode()
def score(i,models):
    v=volume(i)
    pts=grid(i)
    y=pts[:,0,None,None]+DY
    x=pts[:,1,None,None]+DX
    lab=read(i,"class")[y,x]
    valid=(lab==2)|((lab==1)&read(i,"grooved")[y,x])
    h,w=v.shape[-2:]
    eligible=np.flatnonzero(valid.any((1,2))&(pts[:,0]>=56)&(pts[:,1]>=56)&(pts[:,0]<h-56)&(pts[:,1]<w-56))
    idx=np.random.default_rng(4731).choice(eligible,min(512,len(eligible)),replace=False)
    p=pts[idx]
    accum=np.zeros((len(p),8,8),np.float64);weight=np.zeros((8,8))
    for oy in range(-24,25,8):
        for ox in range(-24,25,8):
            a,b=DY-oy,DX-ox
            ww=np.exp(-((a+.5)**2+(b+.5)**2)/(2*9**2))*((a>=-16)&(a<16)&(b>=-16)&(b<16))
            weight+=ww
            for j in range(0,len(p),64):
                xx=norm(tensor([crop(v,cy+oy,cx+ox) for cy,cx in p[j:j+64]]))
                vals=[]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    for m in models:
                        for k in (0,2):
                            pp=m(xx.rot90(k,(-2,-1))).rot90(-k,(-2,-1)).float().sigmoid()
                            vals.append(pp[:,np.clip(32+a,0,63),np.clip(32+b,0,63)])
                accum[j:j+len(xx)]+=torch.stack(vals).mean(0).cpu().numpy()*ww
    blend=(accum/weight)[valid[idx]]
    stitched=np.mean([np.load(DATA/str(i)/f"multiclass_three_way_{s}.npy")[idx,0] for s in SEEDS],axis=0)[valid[idx]]
    truth=lab[idx][valid[idx]]==2
    blocks=((y[idx]//256)*1000+x[idx]//256)[valid[idx]]
    return dict(windows=len(p),sites=len(blend),stitched_recall10=recall(truth,stitched),
                blend_recall10=recall(truth,blend),diff_ci=draws({"block":blocks,"y":truth},blend,stitched))


if __name__=="__main__":
    torch.set_num_threads(2)
    models=[reader("three_way",s) for s in SEEDS]
    result={i:score(i,models) for i in (4,5)}
    (OUT/"overlap.json").write_text(json.dumps(result,indent=2))
    print(result)
