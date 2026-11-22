"""Evaluate local predictions on a fixed CT lattice using donor-only calibration."""
import argparse
import json
import hashlib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from ink_generalization_data import DATA, RUN
from ink_generalization_model import load, norm, tensor, volume, crop, DONORS
from ink_generalization_sites import calibration,safe_blocks,read

OFF=np.arange(-14,16,4)
DY,DX=np.meshgrid(OFF,OFF,indexing="ij")


def grid(i):
    h,w=read(i,"28").shape
    y0=32 if i not in (4,5) else 32+64*((h//5+128+63)//64)
    yy,xx=np.mgrid[y0:h-32:64,32:w-32:64]
    return np.stack((yy.ravel(),xx.ravel()),axis=1)


@torch.inference_mode()
def predict(vol,centers,model):
    outputs=[]
    for a in range(0,len(centers),64):
        batch=norm(tensor([crop(vol,y,x) for y,x in centers[a:a+64]]))
        preds=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for k in (0,2):
                q=model(batch.rot90(k,(-2,-1))).rot90(-k,(-2,-1))
                preds.append(q[:,18:48:4,18:48:4].float().sigmoid())
        outputs.append(torch.stack(preds).mean(0).cpu().numpy())
    return np.concatenate(outputs)


def scores(i,tag):
    dest=DATA/str(i)/(tag+"_lattice.npy")
    if dest.exists():
        return np.load(dest)
    pts=grid(i)
    if tag=="crackle":
        s=read(i,"crackle")[pts[:,0,None,None]+DY,pts[:,1,None,None]+DX]
    else:
        s=predict(volume(i),pts,load(tag).eval())
    np.save(dest,s)
    return s


def rank_ct(i,s,y,x):
    # For every detector, use only CT-derived grooves and the published material mask.
    # A fixed quantile grid makes the score transform independent of optical labels.
    support=(read(i,"mask")[y,x]==255)&read(i,"grooved")[y,x]
    corners=s[support]
    q=np.quantile(corners,np.linspace(0,1,4097))
    return ((np.searchsorted(q,s,side="left")+np.searchsorted(q,s,side="right"))/8194).astype("float32")


def arrays(i,tag):
    centers=grid(i)
    y=centers[:,0,None,None]+DY
    x=centers[:,1,None,None]+DX
    lab=read(i,"class")[y,x]
    grooved=read(i,"grooved")[y,x]
    use=(lab==2)|((lab==1)&grooved)
    if i in DONORS:
        use &= (safe_blocks(centers[:,0],centers[:,1]) & calibration(centers[:,0],centers[:,1]))[:,None,None]
    s=rank_ct(i,scores(i,tag),y,x)
    b=rank_ct(i,scores(i,"crackle"),y,x)
    keys=(y//256)*1000+x//256
    # Predict 128 pixels (~1.0 mm) away on the same row, requiring CT material at that location.
    h,w=read(i,"28").shape
    material=read(i,"mask")
    displaced=np.roll(s,-2,axis=0)
    can_shift=(x+128<w-32)&(material[y,np.minimum(x+128,w-1)]==255)
    return dict(y=lab[use]==2,s=s[use],base=b[use],block=keys[use],shift=displaced[use],can_shift=can_shift[use])


def cutoff(tag):
    donor=[]
    for i in DONORS:
        a=arrays(i,tag)
        donor.append(np.sort(a["s"][~a["y"]]))
    v=np.concatenate([np.quantile(b,np.linspace(0,1,10001)) for b in donor])
    return max(.90,float(np.quantile(v,.90)))


def stats(a,t,low_cutoff=None):
    y,s=a["y"],a["s"]
    fpr,tpr,_=roc_curve(y,s)
    sel=a["can_shift"]
    result=dict(n=len(s),positive=int(y.sum()),blocks=int(len(np.unique(a["block"]))),
      auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),recall10=float(np.interp(.1,fpr,tpr)),
      recall=float((s[y]>=t).mean()),fpr=float((s[~y]>=t).mean()),threshold=t,
      shifted_auc=float(roc_auc_score(y[sel],a["shift"][sel])),aligned_common_auc=float(roc_auc_score(y[sel],s[sel])))
    if low_cutoff is not None:
        hard=y&(a["base"]<low_cutoff)
        result.update(hard_n=int(hard.sum()),hard_recall=float((s[hard]>=t).mean()))
    return result


def draws(a,tag,ref,n=800):
    # Weighted block bootstrap; use fixed score bins for efficient ROC interpolation.
    _,idx=np.unique(a["block"],return_inverse=True)
    count=idx.max()+1
    w=np.random.default_rng(83412).multinomial(count,np.full(count,1/count),size=n)
    def recall(s):
        edges=np.unique(np.quantile(s,np.linspace(0,1,1025)[1:-1]))
        bins=np.searchsorted(edges,s)
        nb=len(edges)+1
        z=np.bincount((idx*2+a["y"].astype(int))*nb+bins,minlength=count*2*nb).reshape(count,2,nb)
        bg=w@z[:,0,::-1];fg=w@z[:,1,::-1]
        # Interpolate recall at the same grooved false positive rate for every bootstrap draw.
        bg=np.column_stack([np.zeros(n),bg.cumsum(1)]);fg=np.column_stack([np.zeros(n),fg.cumsum(1)])
        return np.array([np.interp(.1,b/b[-1],f/f[-1]) if b[-1] and f[-1] else np.nan for b,f in zip(bg,fg)])
    return np.nanquantile(recall(tag)-recall(ref),[.025,.975]).tolist()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def develop(tags):
    rec={}
    for tag in ["crackle",*tags]:
        t=cutoff(tag)
        a=arrays(3,tag)
        rec[tag]=stats(a,t,cutoff("crackle"))
        print(tag,rec[tag],flush=True)
    (RUN/"development.json").write_text(json.dumps(rec,indent=2))


def lock(tags):
    development=json.loads((RUN/"development.json").read_text())
    best=max(tags,key=lambda k:development[k]["recall10"])
    primary_frozen=max([t for t in tags if t.startswith("frozen")],key=lambda k:development[k]["recall10"])
    primary_scratch=max([t for t in tags if t.startswith("scratch")],key=lambda k:development[k]["recall10"])
    arms=list(dict.fromkeys(["crackle",best,primary_frozen,primary_scratch]))
    out=dict(primary=best,frozen=primary_frozen,scratch=primary_scratch,
             thresholds={a:development[a]["threshold"] for a in arms},
             weights={a:digest(RUN/(a+".pt")) for a in arms if a!="crackle"},development_candidates=tags)
    (RUN/"locked.json").write_text(json.dumps(out,indent=2))
    print(out,flush=True)


def final(ids):
    book=json.loads((RUN/"locked.json").read_text())
    for t,d in book["weights"].items():
        assert d==digest(RUN/(t+".pt"))
    for i in ids:
        rec={}
        for tag,t in book["thresholds"].items():
            a=arrays(i,tag)
            rec[tag]=stats(a,t,book["thresholds"]["crackle"])
            if tag!="crackle":
                rec[tag]["delta_recall10_ci"]=draws(a,a["s"],a["base"])
                rec[tag]["delta_recall10"]=rec[tag]["recall10"]-rec["crackle"]["recall10"]
            print(i,tag,rec[tag],flush=True)
        (RUN/f"test_{i}.json").write_text(json.dumps(rec,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["develop","lock","final"])
    p.add_argument("args",nargs="+")
    cmd=p.parse_args()
    torch.set_num_threads(2)
    if cmd.phase=="final":final(list(map(int,cmd.args)))
    elif cmd.phase=="lock":lock(cmd.args)
    else:develop(cmd.args)
