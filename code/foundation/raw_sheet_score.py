"""Evaluate geometry on disjoint z bands and ink on two held-out Paris 4 windings."""
import argparse
import json
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from raw_sheet_model import DATA,OUT,load_model,normalize
from raw_sheet_ink import DATA as INK,digest


def interval(x):
    return np.nanquantile(x,[.025,.975]).tolist()


@torch.inference_mode()
def volume_predictions(models,x):
    batch=torch.from_numpy(x).float().cuda()[:,None]
    batch=normalize(batch)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        prob=torch.stack([m(batch)[0].float().softmax(1) for m in models]).mean(0)
    return prob.cpu().numpy(),batch[:,0].cpu().numpy()


def geometry():
    split=json.loads((OUT/"usable.json").read_text())
    models=[load_model(i) for i in (38,81)]
    sets={}
    for role in ("validation","test"):
        cubes=[]
        for name in split[role]:
            pack=np.load(DATA/"cubes"/(name+".npz"));x=pack["ct"];labels=pack["labels"]
            logits=[];norm=[]
            for j in range(0,len(x),8):
                a,b=volume_predictions(models,x[j:j+8])
                logits.append(a);norm.append(b)
            p=np.concatenate(logits);z=np.concatenate(norm)
            idx=np.s_[:,4:-4:3,4:-4:3,4:-4:3]
            c=labels[idx];im=x[idx];keep=(c!=0)&(im!=0)
            g=p[:,0][idx];matched=0.;n=0
            rng=np.random.default_rng(418)
            for cls,gray,score in zip(c,im,g):
                # Match raw intensity exactly in the same 36³ measured volume.
                both=np.intersect1d(gray[(cls==1)&(gray>0)],gray[(cls>=2)&(gray>0)])
                for value in both:
                    g1=score[(gray==value)&(cls==1)]
                    s1=score[(gray==value)&(cls>=2)]
                    take=min(len(g1),len(s1),6)
                    d=rng.choice(g1,take,replace=False)-rng.choice(s1,take,replace=False)
                    matched+=((d>0)+.5*(d==0)).sum();n+=take
            cubes.append(dict(name=name,c=c[keep],gap=g[keep],surface=p[:,2][idx][keep],
                              intensity=-z[idx][keep],raw=im[keep],pairs=n,win=matched/max(n,1)))
        sets[role]=[v for v in cubes if (v["c"]==1).sum()>=10 and (v["c"]>=2).sum()>=10]
    val=sets["validation"];test=sets["test"]
    def cutoff(field):
        vals=[np.quantile(v[field][v["c"]>=2],np.linspace(0,1,1001)) for v in val]
        return float(np.quantile(vals,.95))
    gate=cutoff("gap");ig=cutoff("intensity")
    rows=[]
    for v in test:
        gap=v["c"]==1;surface=v["c"]==3
        rows.append(dict(name=v["name"],sites=len(gap),gaps=int(gap.sum()),pairs=v["pairs"],
          gap_auc=float(roc_auc_score(gap,v["gap"])),intensity_auc=float(roc_auc_score(gap,v["intensity"])),
          recall=float((v["gap"][gap]>=gate).mean()),fpr=float((v["gap"][~gap]>=gate).mean()),
          intensity_recall=float((v["intensity"][gap]>=ig).mean()),intensity_fpr=float((v["intensity"][~gap]>=ig).mean()),
          matched_win=v["win"],surface_ap=float(average_precision_score(surface,v["surface"])),
          surface_frac=float(surface.mean()),surface_auc=float(roc_auc_score(surface,v["surface"]))))
    rng=np.random.default_rng(423);boot=rng.integers(len(rows),size=(5000,len(rows)))
    avg={}
    for k in ("gap_auc","intensity_auc","recall","fpr","matched_win","surface_ap","surface_auc","surface_frac","intensity_recall","intensity_fpr"):
        v=np.array([r[k] for r in rows]);avg[k]={"mean":float(v.mean()),"interval":interval(v[boot].mean(1))}
    aa=np.array([r["gap_auc"]-r["intensity_auc"] for r in rows])
    summary=dict(validation_cubes=len(val),heldout_cubes=len(rows),cutoff=gate,intensity_cutoff=ig,cubes=rows,means=avg,
                 matched_pairs=sum(r["pairs"] for r in rows),gap_sites=sum(r["gaps"] for r in rows),
                 delta_intensity_auc=float(aa.mean()),delta_intensity_ci=interval(aa[boot].mean(1)),
                 measured_gap_intensity_p10_p50_p90=np.percentile(np.concatenate([v["raw"][v["c"]==1] for v in test]),[10,50,90]).tolist())
    (OUT/"geometry.json").write_text(json.dumps(summary,indent=2))
    print("geometry",avg,flush=True)


def ink(recto=False):
    prefix="adapt_recto_" if recto=="adapt" else "recto_" if recto else ""
    lock=json.loads((OUT/(prefix+"ink_lock.json")).read_text())
    assert lock["scores_sha256"]==digest(OUT/(prefix+"ink_scores.npz"))
    pred=dict(np.load(OUT/(prefix+"ink_scores.npz")));rows=json.loads((INK/"plan.json").read_text())["rows"]
    truth=dict(np.load(INK/"target_truth.npz"));ids=truth["index"];known=truth["known"];labels=truth["ink"]
    assert np.array_equal(ids,[i for i,r in enumerate(rows) if r["role"]=="target"])
    shifts=[[next(i for i,r in enumerate(rows) if r.get("pair")==idx and r["shift_yx"][1]==delta) for idx in ids] for delta in (-64,64)]
    sets=np.array([rows[i]["cohort"] for i in ids]);output={}
    arms=("ink_only","random","geometry_ungated","conditional","gate_removed","joint","surface")
    for cohort in (*sorted(set(sets)),"pooled"):
        sel=np.flatnonzero(sets==cohort) if cohort!="pooled" else np.arange(len(ids))
        ref=labels[sel];k=known[sel];y=ref[k]
        blocks=sets[sel]
        rng=np.random.default_rng(777)
        chunks=[np.where(blocks==b)[0] for b in sorted(set(blocks))]
        draw=np.concatenate([rng.choice(g,(1600,len(g))) for g in chunks],axis=1)
        weights=np.stack([np.bincount(z,minlength=len(sel)) for z in draw])
        def bootstrap(p):
            # Compute the full-precision AP for each resample in fixed score order.
            yy=ref[k].astype("float64");ii=np.broadcast_to(np.arange(len(sel))[:,None,None],k.shape)[k]
            order=np.argsort(-p[k],kind="stable");yy=yy[order];ii=ii[order];v=p[k][order]
            ends=np.r_[np.flatnonzero(v[:-1]!=v[1:]),len(v)-1]
            result=[]
            for w in np.array_split(weights,40):
                a=w[:,ii];tp=np.cumsum(a*yy,axis=1)[:,ends];n=np.cumsum(a,axis=1)[:,ends]
                result.extend((np.diff(tp,axis=1,prepend=0)*tp/np.maximum(n,1)).sum(1)/np.maximum(tp[:,-1],1))
            return np.array(result)
        rec={};boot={}
        for arm in arms:
            p=pred[arm][ids[sel]]
            lateral=[pred[arm][np.asarray(s)[sel]] for s in shifts]
            ap=average_precision_score(y,p[k])
            shifted=np.mean([average_precision_score(y,s[k]) for s in lateral])
            boot[arm]=bootstrap(p)
            rec[arm]=dict(ap=float(ap),auc=float(roc_auc_score(y,p[k])),shift_ap=float(shifted),delta_shift=float(ap-shifted))
            if arm in ("joint","conditional"):
                bs=np.mean([bootstrap(s) for s in lateral],axis=0)
                rec[arm]["shift_interval"]=interval(boot[arm]-bs)
            if arm!="ink_only":
                rec[arm]["delta_vs_ink_only"]=float(ap-rec["ink_only"]["ap"])
                rec[arm]["delta_interval"]=interval(boot[arm]-boot["ink_only"])
        rec["joint"]["delta_vs_conditional"]=float(rec["joint"]["ap"]-rec["conditional"]["ap"])
        rec["joint"]["delta_vs_conditional_ci"]=interval(boot["joint"]-boot["conditional"])
        output[cohort]=dict(windows=len(sel),sites=int(k.sum()),prevalence=float(y.mean()),arms=rec)
    (OUT/(prefix+"ink.json")).write_text(json.dumps(output,indent=2))
    print("ink pooled",output["pooled"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser()
    parser.add_argument("--recto",action="store_true")
    parser.add_argument("--target-geometry",action="store_true")
    opt=parser.parse_args()
    if not (opt.recto or opt.target_geometry):geometry()
    ink("adapt" if opt.target_geometry else opt.recto)
