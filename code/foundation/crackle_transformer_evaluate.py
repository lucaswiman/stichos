"""Paired spatial inference, systematic pixel scoring, and CT-only ink maps."""
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from crackle_probe import PILOTS, REGIONS, load_data
from crackle_transformer import ARMS, as_ct, load_reader
from crackle_transformer_data import DATA, WIDTH, fragment, patch
from crackle_transformer_ssl import FOUNDATION, RUN, SEEDS
from train_cubes import write_json


def summary(values,groups):
    unique,ix=np.unique(groups,return_inverse=True)
    means=np.bincount(ix,weights=values)/np.bincount(ix)
    record=dict(mean=float(means.mean()),groups=unique.tolist(),group_means=means.tolist(),pairs=len(values))
    if len(unique)>=3:
        draw=np.random.default_rng(3021).choice(means,size=(4000,len(means))).mean(1)
        record["interval"]=np.quantile(draw,[.025,.975]).tolist()
    return record


def paired():
    rows=json.loads((DATA/"test.json").read_text())
    outputs={}
    for arm in ARMS:
        arrays=[np.load(RUN/arm/f"scores{s}.npz") for s in SEEDS]
        for t in arrays[0].files:
            pred=np.stack([a[t] for a in arrays])
            assert np.isfinite(pred).all() and ((pred>0)&(pred<1)).all()
            outputs[(arm,t)]=pred
        for a in arrays:
            a.close()
    subsets=dict(paris=[r["name"]!="3" for r in rows],
                 fragment=[r["name"]=="3" and r["size"]==103 and not r["named"] for r in rows],
                 yk=[r["named"] and r["size"]==25 for r in rows],
                 clefts=[r["audited"] and r["size"]==103 for r in rows],
                 clefts25=[r["audited"] and r["size"]==25 for r in rows])
    result={}
    for name,keep in subsets.items():
        group=[r["name"] if name=="paris" else str(r["block"]) for r,k in zip(rows,keep) if k]
        result[name]={}
        for j,control in ((1,"ordinary"),(2,"grooved")):
            scores={};wins={}
            for (arm,mode),all_p in outputs.items():
                p=all_p[:,keep,:]
                delta=p[:,:,0]-p[:,:,j]
                margin=delta.mean(0)
                win=(margin>0)+.5*(margin==0)
                key=arm+"_"+mode
                wins[key]=win
                scores[key]=summary(win,group)
                scores[key]["wins"]=float(win.sum())
                scores[key]["seed_rates"]=[summary((d>0)+.5*(d==0),group)["mean"] for d in delta]
            for comp in ("narrow_raw","no_paris_raw","random_raw","wide_shuffle","wide_interior"):
                scores["wide_minus_"+comp]=summary(wins["wide_raw"]-wins[comp],group)
            result[name][control]=scores
    write_json(RUN/"pairs.json",result)


@torch.inference_mode()
def predict_batch(models,x):
    x=as_ct(x)
    out=[]
    for model,cal in models:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(x)
        out.append(torch.sigmoid(logits*cal["slope"]+cal["intercept"]))
    return torch.stack(out).mean(0).cpu().numpy()


def origins():
    coords={"pilot":(3584,14336),"pilot_r2":(18432,12288)}
    coords.update({"pilot_"+r["name"]:(r["y0"],r["x0"]) for r in
                   json.loads((PILOTS/"more_regions.json").read_text())})
    return coords


def eligible_global(y,x,name,coords,earlier):
    pos=np.array(coords[name])+4*np.array([y-52,x-52])
    # Both the aligned and displaced crops must stay outside earlier regions.
    hi=pos+4*np.array([104,104+128])
    return not any(np.all(pos<np.array(coords[n])+12288) and np.all(hi>coords[n]) for n in earlier)


def metrics(p,y):
    return dict(ap=float(average_precision_score(y,p)),auc=float(roc_auc_score(y,p)),
                prevalence=float(y.mean()),brier=float(np.mean((p-y)**2)),
                mean_probability=float(p.mean()),n=len(y))


def systematic(models):
    coords=origins()
    measurements=[]
    for name in ["3",*REGIONS]:
        if name=="pilot_r7":
            continue
        pos,neg=load_data(name)[1:3]
        ct=(fragment(name) if name=="3" else np.load(PILOTS/name/"s1_ds4_16pl.npy",mmap_mode="r"))
        crops=[];labels=[]
        previous=[] if name=="3" else REGIONS[:REGIONS.index(name)]
        for y in range(104,len(ct)-52,80):
            for x in range(104,ct.shape[1]-180,80):
                if name!="3" and not eligible_global(y,x,name,coords,previous):
                    continue
                a,b=patch(pos,y,x,8),patch(neg,y,x,8)
                if not (a|b).any():
                    continue
                pair=np.stack([patch(ct,y,x),patch(ct,y,x+128)])
                if any((v[...,8]>0).mean()<.98 for v in pair):
                    continue
                crops.append(pair)
                labels.append(np.where(a,1,np.where(b,0,-1)))
        if not crops:
            continue
        p=np.concatenate([predict_batch(models,np.stack(crops[i:i+12]).reshape(-1,104,104,16))
                          for i in range(0,len(crops),12)]).reshape(-1,2,8,8)
        labels=np.stack(labels)
        measurements.append((name,p,labels))
    out={}
    for endpoint in ("Fragment3","Paris4"):
        subset=[(n,p,y) for n,p,y in measurements if (n=="3")==(endpoint=="Fragment3")]
        yy=np.concatenate([y[y>=0] for _,p,y in subset])
        probs=[np.concatenate([p[:,j][y>=0] for _,p,y in subset]) for j in (0,1)]
        out[endpoint]=dict(cores=sum(len(y) for _,_,y in subset),aligned=metrics(probs[0],yy),
                           displaced=metrics(probs[1],yy),per_region={})
        for n,p,y in subset:
            k=y>=0
            if len(np.unique(y[k]))==2:
                out[endpoint]["per_region"][n]=[metrics(p[:,j][k],y[k]) for j in (0,1)]
    write_json(RUN/"systematic.json",out)


def maps(models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data={}
    for name,y,x,h,w in (("3",1492,724,208,448),("pilot_r2",0,0,192,192)):
        ct=(fragment(name) if name=="3" else np.load(PILOTS/name/"s1_ds4_16pl.npy",mmap_mode="r"))
        _,pos,neg,ir=load_data(name)
        if ir is None:
            # Select a well-labeled window by class counts, independently of predictions.
            options=[(min(int(pos[a:a+h,b:b+w].sum()),int(neg[a:a+h,b:b+w].sum())),a,b)
                     for a in range(64,len(ct)-h-64,h) for b in range(64,ct.shape[1]-w-64,w)]
            _,y,x=max(options)
        target=(ir if ir is not None else np.where(pos,0,np.where(neg,255,128)))[y:y+h,x:x+w]
        pred=np.zeros((h,w),np.float32)
        points=[(a,b) for a in range(0,h,8) for b in range(0,w,8)]
        for i in range(0,len(points),24):
            selected=points[i:i+24]
            patches=np.stack([patch(ct,y+a+4,x+b+4) for a,b in selected])
            for (a,b),prob in zip(selected,predict_batch(models,patches)):
                pred[a:a+8,b:b+8]=prob
        source=ct[y:y+h,x:x+w,8]
        data[name]=(source,target,pred)
        np.savez_compressed(RUN/f"map_{name}.npz",probability=pred,yx=[y,x])
    fig,axes=plt.subplots(2,4,figsize=(12,5.4),layout="constrained")
    for i,(name,(ct,truth,pred)) in enumerate(data.items()):
        lo,hi=np.percentile(ct,[1,99])
        axes[i,0].imshow(ct,cmap="gray",vmin=lo,vmax=hi)
        axes[i,1].imshow(truth,cmap="gray")
        im=axes[i,2].imshow(pred,cmap="viridis",vmin=0,vmax=1)
        enlarged=axes[i,3].imshow(pred,cmap="viridis",vmin=.47,vmax=.49)
        axes[i,0].set_ylabel("Fragment 3 · Y/K" if i==0 else "Paris 4 · r2")
        axes[i,1].set_title("Infrared" if i==0 else "Published ink marks")
        for ax in axes[i]:
            ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].set_title("Surface CT");axes[0,2].set_title("Ink probability")
    axes[0,3].set_title("Same map · expanded scale")
    fig.colorbar(im,ax=axes[:,2],shrink=.60)
    fig.colorbar(enlarged,ax=axes[:,3],shrink=.60,ticks=[.47,.48,.49])
    fig.savefig(RUN/"examples.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    paired()
    readers=[load_reader("wide",s) for s in SEEDS]
    systematic(readers)
    maps(readers)
