"""Summarize locked-test AP and compute spatially clustered paired intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/foundation"
OBJECTS=("PHerc0841","PHerc1447")
ARMS=("scratch","coarse","centre","outpaint","matched")


def block_summary(scores, labels, rows, obj):
    """Score histograms by 1,024-pixel physical neighbourhood for clustered resampling."""
    idx=[i for i,r in enumerate(rows) if r["object"]==obj]
    blocks=sorted({(rows[i]["segment"],rows[i]["y"]//1024,rows[i]["x"]//1024) for i in idx})
    good=labels[idx]!=0
    v=scores[idx][good]
    edges=np.unique(np.quantile(v,np.linspace(0,1,1025)[1:-1]))
    counts=np.zeros((len(blocks),len(edges)+1,2),np.int64)
    for i in idx:
        r=rows[i]
        b=blocks.index((r["segment"],r["y"]//1024,r["x"]//1024))
        mask=labels[i]!=0
        s=np.searchsorted(edges,scores[i][mask])
        cls=(labels[i][mask]==2).astype(int)
        counts[b]+=np.bincount(2*s+cls,minlength=2*(len(edges)+1)).reshape(-1,2)
    return counts


def bootstrap_ap(counts,weights):
    out=[]
    for w in np.array_split(weights,10):
        hist=(w @ counts.reshape(len(counts),-1)).reshape(len(w),-1,2)[:,::-1]
        total=hist.sum(-1).cumsum(1)
        pos=hist[:,:,1]
        precision=pos.cumsum(1)/total.clip(min=1)
        ap=(precision*pos).sum(1)/pos.sum(1).clip(min=1)
        ap[pos.sum(1)==0]=np.nan
        out.extend(ap)
    return np.asarray(out)


def argus(rows,labels):
    scores=np.zeros_like(labels,dtype=np.float32)
    for seg in sorted({r["segment"] for r in rows}):
        folder=ROOT/"data"/seg/"maps"
        hmap=np.load(folder/"argus256.npy",mmap_mode="r")
        oy,ox=json.loads((folder/"crop.json").read_text())["origin"]
        for i,r in enumerate(rows):
            if r["segment"]==seg:
                y,x=r["y"]+32-oy,r["x"]+32-ox
                if y<0 or x<0 or y+64>hmap.shape[0] or x+64>hmap.shape[1]:
                    raise ValueError(f"Argus coverage missing at {r}")
                scores[i]=hmap[y:y+64,x:x+64]
    res={}
    for obj in OBJECTS:
        idx=[i for i,r in enumerate(rows) if r["object"]==obj]
        lab=labels[idx]; okay=lab!=0; truth=lab[okay]==2; pr=scores[idx][okay]
        res[obj]=dict(ap=average_precision_score(truth,pr),auc=roc_auc_score(truth,pr),
                      coverage=int(okay.sum()),prevalence=truth.mean())
    return res


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="surface_5000_400")
    args=p.parse_args()
    folder=OUT/args.run
    manifest=json.loads((OUT/"manifest.json").read_text())
    rows=manifest["eval"]
    labels=np.load(OUT/"eval_label.npy",mmap_mode="r")[:,32:96,32:96]
    res={"argus":argus(rows,labels),"branches":{}}
    seeds=sorted(int(f.stem.split("_")[1]) for f in folder.glob("matched_*_full_probe.json"))
    if not seeds:
        raise ValueError("No complete seed")
    res["seeds"]=seeds
    for budget in ("low","full"):
        for mode in ("tune","probe"):
            boots={}
            for arm in ARMS:
                tag=f"{arm}_{budget}_{mode}"
                entry=res["branches"][tag]={}
                for obj in OBJECTS:
                    aps=[];aucs=[];ap_boot=[]
                    for seed in seeds:
                        base=f"{arm}_{seed}_{budget}_{mode}"
                        metric=json.loads((folder/(base+".json")).read_text())["metrics"][obj]
                        aps.append(metric["ap"]);aucs.append(metric["auc"])
                        scores=np.load(folder/(base+"_scores.npy"),mmap_mode="r")
                        hist=block_summary(scores,labels,rows,obj)
                        weights=np.random.default_rng(1804).multinomial(
                            len(hist),np.full(len(hist),1/len(hist)),size=500)
                        ap_boot.append(bootstrap_ap(hist,weights))
                    key=(arm,obj)
                    boots[key]=np.mean(ap_boot,axis=0)
                    delta=boots[key]-boots["scratch",obj]
                    entry[obj]=dict(ap=np.mean(aps),auc=np.mean(aucs),seed_ap=aps,
                                    blocks=len(hist),bootstrap_delta_interval=np.nanquantile(delta,[.025,.975]).tolist())
    path=folder/"summary.json"
    path.write_text(json.dumps(res,indent=2))
    print(path)

if __name__=="__main__":
    main()
