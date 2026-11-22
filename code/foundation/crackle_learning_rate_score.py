"""Freeze donor choices and score matched learning rates at identical ink/groove sites."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import cv2
import numpy as np
import torch

from crackle_learning_rate import RATES, RUN
from extended_texture_overlap import main as audit_overlap
from extended_texture_score import CLEAN, aggregate, win
from extended_texture_sites import DATA, prepare
from longer_texture import RUN as PRIOR_RUN, MAX_STEPS, EVERY, digest
from original_crackle_model import Detector, features, scan
from original_crackle_data import readcase
from sklearn.metrics import average_precision_score
from simple_scale_score import sparse_scan
from train_cubes import write_json


def prep(adjacent_only=False):
    folder = RUN/"adjacent" if adjacent_only else RUN
    previous = json.loads((PRIOR_RUN/"sites.json").read_text())["tiles"]
    tiles = []
    with ThreadPoolExecutor(16) as pool:
        for seg in CLEAN:
            old = [r["origin_yx"] for r in previous if r["segment"]==seg]
            tiles.extend(prepare(seg, pool, excluded_origins=old, adjacent_only=adjacent_only))
    write_json(folder/"sites.json", dict(segments=CLEAN, tiles=tiles))
    audit_overlap(folder)


def variation(values):
    return float(np.sqrt(np.mean(np.diff(values)**2)))


def summarize():
    per_run, per_rate = {}, {}
    for rate in RATES:
        rows = []
        for seed in (0,1):
            key = f"seed{seed}_{rate}"
            d = json.loads((RUN/(key+".json")).read_text())
            h = d["history"]
            assert h[-1]["step"]==MAX_STEPS and d["checkpoint_sha256"]==digest(RUN/(key+".pt"))
            best = next(v for v in h if v["step"]==d["selected"])
            old = json.loads((PRIOR_RUN/f"crackle_{seed}.json").read_text())
            assert d["parent_sha256"]==old["parent_sha256"]
            assert abs(h[0]["validation_loss"]-old["history"][0]["validation_loss"])<.001
            end = [v for v in h if v["step"]>MAX_STEPS-1600]
            coarse = [v for v in h if v["step"]%EVERY==0]
            full_best = max(coarse, key=lambda v: v["validation_ap"])
            paired_archive = [v for v in coarse if v["step"]<=old["history"][-1]["step"]]
            item = dict(selected_step=best["step"], rule_stop=d["rule_stop"],
                        selected_ap=best["validation_ap"], selected_loss=best["validation_loss"],
                        full_budget_best_ap=full_best["validation_ap"], full_budget_best_step=full_best["step"],
                        selected_sha256=d["checkpoint_sha256"],
                        loss_jump_rms_100=variation([v["validation_loss"] for v in h]),
                        loss_jump_rms_400=variation([v["validation_loss"] for v in coarse]),
                        fixed_train_jump_rms=variation([v["fixed_train_loss"] for v in h]),
                        ap_jump_rms=variation([v["validation_ap"] for v in h]),
                        early_loss_jump_rms=variation([v["validation_loss"] for v in h if v["step"]<=4000]),
                        late_loss_jump_rms=variation([v["validation_loss"] for v in h if v["step"]>=8000]),
                        batch_sd=float(np.mean([v["batch_sd"] for v in h[1:]])),
                        tail_validation_ap=float(np.mean([v["validation_ap"] for v in end])),
                        tail_validation_loss=float(np.mean([v["validation_loss"] for v in end])),
                        tail_batch_mean=float(np.mean([v["batch_mean"] for v in end])))
            if rate=="1e-4":
                item["archive_ap_mean_abs_difference"]=float(np.mean([abs(a["validation_ap"]-b["validation_ap"])
                                            for a,b in zip(paired_archive,old["history"],strict=True)]))
            per_run[key]=item
            rows.append(item)
        per_rate[rate]={k:float(np.mean([r[k] for r in rows])) for k in (
            "selected_ap","selected_loss","full_budget_best_ap","loss_jump_rms_100","loss_jump_rms_400","fixed_train_jump_rms",
            "batch_sd","ap_jump_rms","early_loss_jump_rms","late_loss_jump_rms",
            "tail_validation_ap","tail_validation_loss","tail_batch_mean")}
    winner=max(RATES,key=lambda rate:per_rate[rate]["selected_ap"])
    write_json(RUN/"validation.json",dict(selected_rate=winner,per_rate=per_rate,per_run=per_run))
    return winner


def ensemble(rate):
    models = []
    for seed in (0,1):
        path = RUN/f"seed{seed}_{rate}.pt" if rate!="archived" else PRIOR_RUN/f"crackle_{seed}.pt"
        m = Detector().cuda().eval()
        m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        models.append(m)
    return models


def tile_input(row):
    path = DATA/"tiles"/(row["tile"]+".npz")
    if digest(path)!=row["sha256"]:
        raise ValueError(f"Tile changed: {path}")
    with np.load(path) as d:
        im = cv2.resize(d["ct"],None,fx=1.2,fy=1.2,interpolation=cv2.INTER_CUBIC)
    padded = np.pad(features(im),((0,0),(16,48),(16,48)),mode="reflect")
    coords = np.rint((np.array(row["pairs"]).reshape(-1,2)+.5)*1.2-.5).astype(int)
    starts, idx = np.unique(coords//32*32,axis=0,return_inverse=True)
    patches = np.stack([padded[:,y:y+64,x:x+64] for y,x in starts])
    return patches, np.column_stack([idx,coords%32+16])


def lock():
    # The patience stop makes each selected checkpoint immutable even if its diagnostic run continues.
    by_rate = {}
    for rate in RATES:
        entries = []
        for seed in (0,1):
            path = RUN/f"seed{seed}_{rate}.pt"
            run = json.loads(path.with_suffix(".json").read_text())
            sha = digest(path)
            if "rule_stop" not in run or sha!=run["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint selection is unfinished for {path.name}")
            selected = next(v for v in run["history"] if v["step"]==run["selected"])
            entries.append(dict(seed=seed,step=selected["step"],ap=selected["validation_ap"],sha256=sha))
        by_rate[rate] = entries
    rate = max(RATES,key=lambda k: np.mean([v["ap"] for v in by_rate[k]]))
    write_json(RUN/"selection.json",dict(selected_rate=rate,checkpoints=by_rate))
    return rate


def score():
    selected = lock()
    models = {rate:ensemble(rate) for rate in (*RATES,"archived")}
    result = {}
    for cohort, folder in [("additional",RUN), ("adjacent",RUN/"adjacent"), ("earlier",PRIOR_RUN)]:
        exclude = {r["tile"] for r in json.loads((folder/"overlap.json").read_text())["matches"]}
        plan = json.loads((folder/"sites.json").read_text())["tiles"]
        rows = []
        for r in plan:
            if r["segment"] not in CLEAN or r["tile"] in exclude:
                continue
            x, idx = tile_input(r)
            u = dict(segment=r["segment"], tile=r["tile"], n=len(r["pairs"]))
            for rate, ens in models.items():
                p=sparse_scan(ens,x,idx).reshape(-1,3)
                u[rate]=dict(hard=float(win(p,2).mean()),ordinary=float(win(p,1).mean()))
            rows.append(u)
        stats={}
        for rate in models:
            stats[rate]=dict(hard=aggregate(rows,CLEAN,"hard",rate), ordinary=aggregate(rows,CLEAN,"ordinary",rate),
                             vs_reference=aggregate(rows,CLEAN,"hard",rate,"1e-4"),
                             vs_archived=aggregate(rows,CLEAN,"hard",rate,"archived"))
        result[cohort]=dict(tiles=len(rows),pairs=sum(r["n"] for r in rows),scores=stats,rows=rows)
    old=json.loads((PRIOR_RUN/"prospective.json").read_text())["cohorts"]["primary"]
    assert result["earlier"]["pairs"]==old["pairs"]
    archive_difference = result["earlier"]["scores"]["archived"]["hard"]["mean"]-old["scores"]["extended"]["hard"]["mean"]
    if abs(archive_difference)>.001:
        raise ValueError(f"Archived sparse evaluation differs by {archive_difference}")
    write_json(RUN/"scroll.json",dict(selected_rate=selected,archive_replay_difference=archive_difference,cohorts=result))
    images = json.loads((PRIOR_RUN.parent/"simple_scale/texture_results.json").read_text())["reserved_images"]
    ap={rate:[] for rate in models}
    for name in images:
        image, labels=readcase(name)
        crop=np.s_[12:-12,12:-12]
        y=labels[crop].ravel()>0
        for rate,ens in models.items():
            probabilities=np.mean([scan(m,image) for m in ens],axis=0)
            ap[rate].append(float(average_precision_score(y,probabilities[crop].ravel())))
    write_json(RUN/"reserved_images.json",dict(images=images,ap=ap,means={k:float(np.mean(v)) for k,v in ap.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","prepare-adjacent","score","summarize"))
    args=p.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    if args.action.startswith("prepare"):
        prep(args.action=="prepare-adjacent")
    elif args.action=="summarize":
        summarize()
    else:
        score()

