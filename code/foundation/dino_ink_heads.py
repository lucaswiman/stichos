"""Screen released DINOvol attention heads on donors and intervene on native CT."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dino_ink_heads_hooks import HeadHooks, query_grid
from dino_surface import load_backbone,normalization

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/foundation/dino_ink_heads"
DATA=ROOT/"data/paris_transfer"
LAYERS=tuple(range(24))
DEPTHS=(-57.6,0.,57.6)


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    temp=path.with_suffix(".part")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(path)


def signed_regions(data):
    regions=np.load(data/"regions.npz",allow_pickle=False)
    pts=regions["points"]
    assert pts.shape[1:]==(3,12,12,3)
    return pts,regions["geometry"].astype(bool)


def rows(data):
    plan=read(data/"plan.json")
    return plan["rows"] if isinstance(plan,dict) else plan


def make_mapping(folder,rows,idx):
    """Use the native producer's explicit split from a small interoperability file."""
    split=read(folder/"donor_split.json")
    fit=np.asarray(split["fit"],int);val=np.asarray(split["selection"],int)
    if set(fit)&set(val) or not set(fit)|set(val)<=set(idx):
        raise ValueError("Inconsistent donor split")
    return fit,val,split


def plan(data,folder):
    rec=rows(data)
    donors=[r for r in rec if r["role"]=="donor"]
    objects={str(r["index"]):r["object"] for r in donors}
    # Whole native mesh blocks; select blocks by geometry and seeded order only.
    rng=np.random.default_rng(7719)
    fit=[];selection=[]
    for obj in sorted(set(objects.values())):
        by_block={}
        for r in donors:
            if r["object"]==obj:
                group=(r["cohort"],tuple(r["block"]))
                by_block.setdefault(group,[]).append(r["index"])
        keys=sorted(by_block)
        n=max(1,round(len(keys)/3))
        held=set(rng.permutation(len(keys))[:n].tolist())
        for ix,k in enumerate(keys):
            (selection if ix in held else fit).extend(by_block[k])
    save(folder/"donor_split.json",dict(fit=sorted(fit),selection=sorted(selection),objects=objects))
    target=[r for r in rec if r["role"]=="target"]
    shifted=[r for r in rec if r["role"]=="shifted"]
    pairs=[dict(aligned=r["index"],shifts=[v["index"] for v in shifted if v["pair"]==r["index"]],
                block=f"{r['cohort']}:{r['block'][0]},{r['block'][1]}") for r in target]
    if any(not r["shifts"] for r in pairs):raise ValueError("Missing a lateral target control")
    save(folder/"target_pairs.json",pairs)
    save(folder/"target_indices.json",sorted({i for r in pairs for i in [r["aligned"],*r["shifts"]]}))


@torch.inference_mode()
def capture(data,indices,selected,phase,folder,batch,ablate=()):
    """Read measured CT and coordinates only; no target labels enter feature extraction."""
    ct=np.load(data/"ct.npy",mmap_mode="r")
    points,geometry=signed_regions(data)
    side=ct.shape[-1]
    assert tuple(ct.shape[1:])==(side,side,side) and side%8==0
    grid=(side//8,)*3
    model=load_backbone("dino",torch.device("cuda"))
    cap_layers=tuple(sorted(set(layer for layer,_ in selected)))
    layers_to_pos={layer:i for i,layer in enumerate(cap_layers)}
    test={"device":torch.cuda.get_device_name(),"prefix_tokens":5,"heads":16,"head_dim":54,"side":side}
    head_values=[];final_values=[];intensity=[]
    for start in range(0,len(indices),batch):
        ix=indices[start:start+batch]
        norm=np.stack(list(normalization(ct[ix])))
        vol=torch.from_numpy(norm).float().cuda()[:,None]
        loc=points[ix]
        if phase=="donors":
            loc=loc[:,1:2,::2,::2]
        qshape=loc.shape[1:-1]
        coords=torch.from_numpy(np.nan_to_num(loc,nan=0).copy()).cuda().float().reshape(len(ix),-1,3)
        def run():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                return model.forward_features(vol,view_kind="global")["x_norm_patchtokens"]
        baseline=run() if start==0 and not ablate else None
        with HeadHooks(model,grid,coords,cap_layers,ablate) as h:
            features=run()
        if baseline is not None:
            test["max_capture_error"]=float((features-baseline).abs().max())
            if not torch.equal(features,baseline):raise ValueError("Capture altered native DINO output")
        final=query_grid(features,grid,coords)
        final_values.append(final.reshape(len(ix),*qshape,864).cpu().half().numpy())
        if selected:
            all_v=torch.stack([h.values[layer] for layer in cap_layers],dim=2)
            value=all_v[:,:,[layers_to_pos[layer] for layer,_ in selected],[head for _,head in selected]]
            head_values.append(value.reshape(len(ix),*qshape,len(selected),54).cpu().half().numpy())
        intensity.append(query_grid(vol.flatten(2).transpose(1,2),(side,)*3,coords,patch=1)
                         .reshape(len(ix),*qshape).cpu().numpy())
    dest=folder/(phase+".npz")
    np.savez(dest,index=indices,final=np.concatenate(final_values),
             heads=np.concatenate(head_values) if selected else np.empty(0),
             raw=np.concatenate(intensity),selected=np.asarray(selected),geometry=geometry[indices])
    save(folder/(phase+"_audit.json"),test)
    print(phase,len(indices),test,flush=True)


def discriminants(features,y):
    """Per-head class mean difference, diagonally standardized within fitting donors."""
    x=features.astype(np.float32)
    mean=x.mean(0);variance=x.var(0)
    w=(x[y].mean(0)-x[~y].mean(0))/(variance+.1*variance.mean(-1,keepdims=True)+1e-8)
    return mean,w


def score(x,mean,w):
    return np.sum((x.astype(np.float32)-mean)*w,axis=-1)


def metrics(y,s):
    return dict(ap=float(average_precision_score(y,s)),auc=float(roc_auc_score(y,s)),
                prevalence=float(y.mean()),n=int(len(y)))


def choose(data,folder):
    packed=np.load(folder/"donors.npz")
    donor=np.load(data/"donor_truth.npz")
    idx=packed["index"]
    fit,val,split=make_mapping(folder,rows(data),idx)
    pmap={int(i):k for k,i in enumerate(idx)}
    tmap={int(i):k for k,i in enumerate(donor["index"])}
    heads=packed["heads"][:,0]
    end=packed["final"][:,0]
    geom=packed["geometry"][:,::2,::2]
    features={};target={};owners={}
    for key,subset in (("fit",fit),("selection",val)):
        pi=np.array([pmap[int(i)] for i in subset])
        ti=np.array([tmap[int(i)] for i in subset])
        valid=donor["known"][ti,::2,::2].astype(bool)&geom[pi]
        features[key]=heads[pi][valid]
        target[key]=donor["ink"][ti,::2,::2][valid].astype(bool)
        owners[key]=np.broadcast_to(np.array([split["objects"][str(i)] for i in subset])[:,None,None],
                                    valid.shape)[valid]
        if key=="fit":
            fm,fw=discriminants(end[pi][valid],target[key])
    m,w=discriminants(features["fit"],target["fit"])
    s=score(features["selection"],m,w)
    rank_score=np.zeros(s.shape[1]);contributing=[]
    all_ap={}
    for obj in sorted(set(owners["selection"])):
        good=owners["selection"]==obj;y=target["selection"][good]
        if len(np.unique(y))!=2:continue
        p=np.array([average_precision_score(y,t) for t in s[good].T])
        all_ap[str(obj)]=p.tolist();rank_score+=p-y.mean();contributing.append(str(obj))
    if not contributing:raise ValueError("No evaluable donor selection object")
    rank_score/=len(contributing)
    selected=int(np.argmax(rank_score));layer,head=divmod(selected,16)
    magnitude=np.sqrt(np.mean(features["fit"].astype(np.float32)**2,axis=(0,2)))
    peers=[i for i in range(16*layer,16*(layer+1)) if i!=selected]
    matched=min(peers,key=lambda i:(abs(magnitude[i]-magnitude[selected]),i))
    random=int(np.random.default_rng(7719).choice([i for i in peers if i!=matched]))
    ids=[selected,matched,random]
    info=dict(indexes=ids,heads=[list(divmod(i,16)) for i in ids],roles=["selected","rms_matched","random"],
              candidate_count=len(rank_score),selection_score=rank_score.tolist(),selection_ap=all_ap,
              rms=magnitude.tolist(),objects=contributing,fit_n=len(target["fit"]),selection_n=len(target["selection"]),
              fit_positive=int(target["fit"].sum()),selection_positive=int(target["selection"].sum()),
              fit_objects=dict(Counter(owners["fit"])),fit_specimen_ids=fit.tolist(),selection_specimen_ids=val.tolist())
    np.savez(folder/"fixed_readouts.npz",head_mean=m[ids],head_weight=w[ids],final_mean=fm,final_weight=fw)
    save(folder/"selection.json",info)
    print("locked",info["heads"],"selection scores",rank_score[ids],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["plan","donors","select","target"])
    p.add_argument("--data",type=Path,default=DATA);p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--batch",type=int,default=2)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2)
    if a.phase=="plan":
        plan(a.data,a.out)
    elif a.phase=="donors":
        ids=np.load(a.data/"donor_truth.npz")["index"].astype(int)
        capture(a.data,ids,[(l,h) for l in LAYERS for h in range(16)],"donors",a.out,a.batch)
    elif a.phase=="select":choose(a.data,a.out)
    else:
        ids=np.array(read(a.out/"target_indices.json"),int)
        heads=[tuple(t) for t in read(a.out/"selection.json")["heads"]]
        capture(a.data,ids,heads,"target",a.out,a.batch)
        for name,h in zip(("selected","rms_matched","random"),heads):
            capture(a.data,ids,[],"ablated_"+name,a.out,a.batch,[h])

if __name__=="__main__":
    main()
