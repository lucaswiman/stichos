"""Compare locked original-size checkpoints on registered, score-blind Paris 4 tiles."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from extended_texture_sites import DATA, SEGMENTS, SIDE, distances
from longer_texture import RUN, PREVIOUS, digest
from original_crackle_data import OUT as ORIGINAL, readcase
from original_crackle_model import TRAIN, scan, Detector
from original_crackle_raw import original, warp
from raw_sheet_model import DATA as SHEET_DATA, OUT as SHEET_OUT, normalize
from simple_scale import make_model
from simple_scale_score import rolled_features, sparse_scan, pair_scores, regional, differences
from train_cubes import atomic, write_json

ARMS = ("original","previous","extended")
CLEAN = tuple(k for k in SEGMENTS if k[-4:] not in TRAIN)


def checkpoints(task):
    seeds = (0,1) if task=="crackle" else (38,81)
    models, files = {}, {}
    for arm in ARMS:
        models[arm], files[arm] = [], []
        for seed in seeds:
            if arm=="original":
                path = ORIGINAL/f"texture_{seed}.pt" if task=="crackle" else SHEET_OUT/f"adapt_recto_{seed}.pt"
            elif arm=="previous":
                path = PREVIOUS/f"{task}_longer_{seed}.pt"
            else:
                path = RUN/f"{task}_{seed}.pt"
                log = json.loads(path.with_suffix(".json").read_text())
                if "stop" not in log:
                    raise RuntimeError(f"Training is still in progress for {task} seed {seed}")
                assert log["checkpoint_sha256"]==digest(path)
                assert log["parent_sha256"]==digest(PREVIOUS/f"{task}_longer_{seed}.pt")
            model = Detector().cuda() if task=="crackle" else make_model(task, seed, "longer")
            model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            models[arm].append(model.eval())
            files[arm].append(dict(path=str(path.relative_to(RUN.parents[2])),sha256=digest(path)))
    write_json(RUN/(task+"_selection.json"),files)
    return models


def win(values, control):
    d = values[:,0]-values[:,control]
    return (d>0) + .5*(d==0)


def tile_metrics(p, row, pos, neg, ct):
    pairs = np.array(row["pairs"])
    def sample(coords):
        iy,ix = np.rint((coords+.5)*1.2-.5).astype(int).transpose(2,0,1)
        return p[iy,ix]
    values = sample(pairs)
    roi = np.mgrid[64:SIDE-64:6,64:SIDE-64:6].reshape(2,-1).T
    y,x = roi.T
    fg = distances(pos & (ct>0))[y,x]>=4
    bg = distances(neg & (ct>0))[y,x]>=4
    measured = distances(ct>0)
    shift = np.array([0,64])
    def okay(q):
        return ((q>=30)&(q<SIDE-30)).all(axis=(1,2)) & (measured[tuple(q.transpose(2,0,1))]>=30).all(1)
    common = okay(pairs+shift)&okay(pairs-shift)&okay(pairs)
    labels = fg[fg|bg]
    dense = sample(roi[fg|bg,None])[:,0]
    result = dict(hard=float(win(values,2).mean()), ordinary=float(win(values,1).mean()),
                  n=len(pairs), prevalence=float(labels.mean()),ap=float(average_precision_score(labels,dense)),
                  auc=float(roc_auc_score(labels,dense)),shift_pairs=int(common.sum()))
    if common.any():
        a = win(values[common],2).mean()
        s = np.mean([win(sample(pairs[common]+direction*shift),2).mean() for direction in (-1,1)])
        result.update(aligned_common=float(a), shifted=float(s), alignment_gain=float(a-s))
    return result


def aggregate(rows, segments, key, arm, reference=None):
    # Keep models paired within each tile, then give each contributing segment equal weight.
    units = {}
    for seg in segments:
        vals = [r[arm][key]-(r[reference][key] if reference else 0) for r in rows
                if r["segment"]==seg and key in r[arm]]
        if vals:
            units[seg] = np.array(vals)
    rng = np.random.default_rng(49418)
    samples = 10000
    # Each bootstrap replicate draws whole segments and then whole tiles within each draw.
    ids = rng.integers(len(units),size=(samples,len(units)))
    means = np.zeros((samples,len(units)))
    per_segment = {}
    for j,(name,u) in enumerate(units.items()):
        for k in range(len(units)):
            which = ids[:,k]==j
            drawn = rng.integers(len(u),size=(int(which.sum()),len(u)))
            means[which,k] = u[drawn].mean(1)
        local = u[rng.integers(len(u),size=(samples,len(u)))].mean(1)
        per_segment[name] = [float(u.mean()),*np.quantile(local,[.025,.975]).tolist()]
    return dict(mean=float(np.mean([v.mean() for v in units.values()])),
                interval=np.quantile(means.mean(1),[.025,.975]).tolist(),segments=per_segment)


@torch.inference_mode()
def prospective(models):
    plan = json.loads((RUN/"sites.json").read_text())
    audit = json.loads((RUN/"overlap.json").read_text())
    exclude = {r["tile"] for r in audit["matches"] if r["tile"][:14] in CLEAN}
    rows = []
    shown = set()
    for row in plan["tiles"]:
        if row["tile"] in exclude:
            continue
        path = DATA/"tiles"/(row["tile"]+".npz")
        assert digest(path)==row["sha256"]
        with np.load(path) as d:
            ct,pos,neg = (d[k] for k in ("ct","pos","neg"))
        im = cv2.resize(ct,None,fx=1.2,fy=1.2,interpolation=cv2.INTER_CUBIC)
        rec = {k:row[k] for k in ("tile","segment","origin_yx")}
        example = row["segment"] in CLEAN and row["segment"] not in shown
        arrays = dict(ct=ct,pos=pos,neg=neg,pairs=row["pairs"])
        for arm, ensemble in models.items():
            p = np.mean([scan(model,im) for model in ensemble],axis=0)
            rec[arm] = tile_metrics(p,row,pos,neg,ct)
            if example:
                arrays[arm]=p
        if example:
            shown.add(row["segment"])
            atomic(RUN/("example_"+row["tile"]+".npz"),lambda f: np.savez_compressed(f,**arrays))
        rows.append(rec)
    result = {}
    for name,segments in [("primary",CLEAN),("possible_training_sources",[s for s in SEGMENTS if s not in CLEAN])]:
        cohort=[r for r in rows if r["segment"] in segments]
        stats = {arm:{k:aggregate(cohort,segments,k,arm) for k in ("hard","ordinary","alignment_gain","aligned_common","shifted","ap","auc","prevalence")}
                 for arm in models}
        for ref in ("original","previous"):
            stats["extended_vs_"+ref] = {k:aggregate(cohort,segments,k,"extended",ref) for k in ("hard","ap","auc")}
        stats["previous_vs_original"] = {"hard":aggregate(cohort,segments,"hard","previous","original")}
        result[name] = dict(tiles=len(cohort),pairs=sum(r["original"]["n"] for r in cohort),
                            shift_pairs=sum(r["original"]["shift_pairs"] for r in cohort),scores=stats)
    write_json(RUN/"prospective.json",dict(cohorts=result,excluded=sorted(exclude),rows=rows))
    print("primary", result["primary"]["scores"]["extended"]["hard"],flush=True)


def earlier(models):
    # Evaluate the exact previous Paris 4 pairing, the two historical outlines and the seven reserved images.
    x, idx, names = rolled_features()
    hard = {arm:regional(pair_scores(sparse_scan(m,x,idx)),names) for arm,m in models.items()}
    same = differences({"original":hard["original"],"longer":hard["previous"],"extended":hard["extended"]})
    assert abs(same["longer"]["mean"][0]-.71152153558)<.0001
    old = json.loads((PREVIOUS/"texture_results.json").read_text())
    reg = json.loads((ORIGINAL/"native_registration.json").read_text())
    full = np.mean([scan(m,original()) for m in models["extended"]],axis=0)
    historical = {}
    for name in ("pi","sigma"):
        ref = np.load(ORIGINAL/(name+"_native_map.npz"))
        p = warp(full,reg[name]["affine"],ref["reference"].shape)
        k = ref["eligible"]
        historical[name] = float(roc_auc_score(ref["reference"][k],p[k]))
    aps = []
    for name in old["reserved_images"]:
        im,y = readcase(name)
        p = np.mean([scan(m,im) for m in models["extended"]],axis=0)
        k = np.s_[12:-12,12:-12]
        aps.append(float(average_precision_score(y[k].ravel()>0,p[k].ravel())))
    community = differences({"original":np.array(old["reserved_ap"]["original"]["groups"]),
                             "longer":np.array(old["reserved_ap"]["longer"]["groups"]), "extended":np.array(aps)})
    write_json(RUN/"previous_benchmarks.json",dict(pairs=same,historical=historical,community=community))


@torch.inference_mode()
def faces():
    models = checkpoints("face")
    split=json.loads((SHEET_OUT/"adapt_recto_split.json").read_text())
    scores = {arm:[] for arm in ARMS}
    for name in split["test"]:
        with np.load(SHEET_DATA/"recto"/(name+".npz")) as arrays:
            ct,y = arrays["ct"],arrays["recto"]
        ix = np.s_[:,4:-4:3,4:-4:3,4:-4:3]
        ok = ct[ix]>0
        for arm,ens in models.items():
            predictions=[]
            for start in range(0,len(ct),8):
                x=normalize(torch.from_numpy(ct[start:start+8]).cuda().float()[:,None])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    fields=[]
                    for m in ens:
                        g,f,_=m(x)
                        fields.append((1-g.float().softmax(1)[:,0])*f[:,0].float().sigmoid())
                predictions.append(torch.stack(fields).mean(0).cpu().numpy())
            scores[arm].append(float(average_precision_score(y[ix][ok],np.concatenate(predictions)[ix][ok])))
    results = differences({"original":np.array(scores["original"]),"longer":np.array(scores["previous"]),
                           "extended":np.array(scores["extended"])})
    write_json(RUN/"face_results.json",dict(cubes=split["test"],scores=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["texture","face"])
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    if args.task=="texture":
        models=checkpoints("crackle")
        prospective(models)
        earlier(models)
    else:
        faces()

