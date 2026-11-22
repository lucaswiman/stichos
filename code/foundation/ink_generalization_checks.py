"""Fresh-specimen controls for geometry, local CT confounds and pretraining."""
import json
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from ink_generalization_data import DATA, RUN
from ink_generalization_model import crop,load,norm,tensor,volume
from ink_generalization_score import arrays,draws,grid,OFF,DY,DX,scores
from ink_generalization_sites import read
from original_crackle_model import normalize
from original_crackle_evaluate import baseline


@torch.inference_mode()
def perturb(m,vol,pts,seed):
    def output(xx):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p=sum(m(xx.rot90(k,(-2,-1))).rot90(-k,(-2,-1)).float().sigmoid() for k in (0,2))*.5
        return p[:,18:48:4,18:48:4].cpu().numpy()
    rng=np.random.default_rng(seed)
    order=np.arange(4096).reshape(8,8,8,8).transpose(0,2,1,3).reshape(64,64)
    out={k:[] for k in ("aligned","shuffled","reversed","depth_mean")}
    for start in range(0,len(pts),32):
        x=norm(tensor([crop(vol,y,x) for y,x in pts[start:start+32]]))
        index=np.stack([rng.permutation(row) for row in order]).reshape(8,8,8,8).transpose(0,2,1,3).reshape(-1)
        y=x.flatten(2)[:,:,index].reshape_as(x)
        for k,xx in (("aligned",x),("shuffled",y),("reversed",x.flip(1)),("depth_mean",x.mean(1,keepdim=True).expand_as(x))):
            out[k].append(output(xx))
    return {k:np.concatenate(v) for k,v in out.items()}


def extra(i):
    book=json.loads((RUN/"locked.json").read_text())
    tag=book["primary"]
    a=arrays(i,tag);s=arrays(i,book["scratch"])
    assert np.array_equal(a["y"],s["y"])
    rec={"primary_minus_scratch_recall10_ci":draws(a,a["s"],s["s"])}
    pts=grid(i)
    yy=pts[:,0,None,None]+DY; xx=pts[:,1,None,None]+DX
    y,x=np.broadcast_arrays(yy,xx)
    y,x=y.ravel(),x.ravel()
    lab=read(i,"class")[y,x]
    neg=(lab==1)&read(i,"grooved")[y,x]
    im=read(i,"28")
    z=normalize(im)
    mu=cv2.GaussianBlur(z,(0,0),4)
    sd=np.sqrt(np.maximum(cv2.GaussianBlur(z*z,(0,0),4)-mu**2,1e-8))
    groove=baseline(im)
    f=np.column_stack((mu[y,x],sd[y,x],groove[y,x]))
    # Match one nearby bare site to each optical ink site on CT appearance.
    f=f/np.maximum(f[neg].std(0),1e-8)
    features=np.column_stack((y/100,x/100,f))
    p=np.flatnonzero(lab==2)[::3]
    b=np.flatnonzero(neg)
    _,j=cKDTree(features[b]).query(features[p])
    j=b[j]
    keep=(np.hypot(y[p]-y[j],x[p]-x[j])<=140)&(np.abs(f[p]-f[j]).max(1)<=.5)
    p,j=p[keep],j[keep]
    groups=(y[p]//256)*1000+x[p]//256
    unique=np.unique(groups)
    rec["pairs"]=len(p);rec["blocks"]=len(unique)
    rec["matched"]={}
    for key in ("crackle",tag,book["scratch"]):
        pred=scores(i,key).ravel()
        w=(pred[p]>pred[j])+.5*(pred[p]==pred[j])
        rates=np.array([w[groups==g].mean() for g in unique])
        v=np.random.default_rng(738).choice(rates,size=(2000,len(rates))).mean(1)
        rec["matched"][key]=[float(rates.mean()),*np.quantile(v,[.025,.975]).tolist()]
    # Calculate perturbations on a prespecified uniform quarter of lattice windows.
    idx=np.random.default_rng(498).choice(len(pts),len(pts)//4,replace=False)
    c=read(i,"class")[yy[idx],xx[idx]]
    eligible=(c==2)|((c==1)&read(i,"grooved")[yy[idx],xx[idx]])
    checks=perturb(load(tag).eval(),volume(i),pts[idx],2218)
    rec["perturbation_auc"]={k:float(roc_auc_score(c[eligible]==2,v[eligible])) for k,v in checks.items()}
    (RUN/f"controls_{i}.json").write_text(json.dumps(rec,indent=2))
    print(i,rec,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2);cv2.setNumThreads(2)
    for i in (4,5):
        extra(i)
