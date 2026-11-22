"""Fit only on Fragment 1. Score matched pairs and their shared spatial replicates."""
from collections import Counter
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from crackle_data import OUT
from crackle_probe import BLOCK, PILOTS, REGIONS, SIZES


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def paris_regions():
    coords = {"pilot": (3584,14336), "pilot_r2": (18432,12288)}
    coords.update({"pilot_"+r["name"]: (r["y0"],r["x0"]) for r in
                   json.loads((PILOTS/"more_regions.json").read_text())})
    seen, kept = [], []
    for name in REGIONS:
        y0,x0=coords[name]
        for r in read(name):
            y,x = np.array(r["block"])*BLOCK*4 + [y0,x0]
            hi_y,hi_x = np.minimum([y+4*BLOCK,x+4*BLOCK],[y0+12288,x0+12288])
            if any(y<b+12288 and hi_y>b and x<a+12288 and hi_x>a for b,a in seen):
                continue
            kept.append(r)
        seen.append((y0,x0))
    return kept


def fit(rows, key, mixed_controls=False):
    # Conditional logistic regression on pair differences removes shared offsets.
    a = np.array([r["features"][key] for r in rows])
    counts = Counter(tuple(r["block"]) for r in rows)
    weight = np.array([1/counts[tuple(r["block"])] for r in rows])
    diff = a[:,0]-a[:,1]
    if mixed_controls:
        diff = np.concatenate([diff,a[:,0]-a[:,2]])
        weight = np.tile(weight/2,2)
    scale = np.sqrt(np.average(diff**2,axis=0,weights=weight)).clip(1e-6)
    design = np.concatenate([diff,-diff])/scale
    model = LogisticRegression(C=1,fit_intercept=False,max_iter=800).fit(
        design,np.repeat([1,0],len(diff)),sample_weight=np.tile(weight/2,2))
    return model.coef_[0]/scale


def summarize(rows, weights, regional=False):
    if not rows:
        return None
    groups = [r["name"] if regional else (r["name"],*r["block"]) for r in rows]
    unique = sorted(set(groups))
    ix = np.array([unique.index(g) for g in groups])
    draws = np.random.default_rng(3021).multinomial(len(unique),
                        np.full(len(unique),1/len(unique)),size=3000)/len(unique)
    def stats(win):
        group = np.bincount(ix,weights=win)/np.bincount(ix)
        result = dict(rate=float(group.mean()), pair_mean=float(np.mean(win)), by_group=group.tolist())
        if len(unique)>=3:
            result["interval"] = np.quantile(draws@group,[.025,.975]).tolist()
        return result
    item = dict(pairs=len(rows),groups=len(unique),group_ids=unique,
                spatial_blocks=len(set((r["name"],*r["block"]) for r in rows)),
                fully_inked_pairs=sum(r["pure"] for r in rows),
                median_ink_fraction=float(np.median([r["fraction"] for r in rows])),
                controls={})
    for j,control in ((1,"nearest"),(2,"fissure_enriched")):
        measure = {}
        where = np.array([r["yx"] for r in rows])
        measure["median_distance_mm"] = float(np.median(np.linalg.norm(where[:,0]-where[:,j],axis=1))*
                                               (.00972 if rows[0]["name"]=="3" else .0096))
        wins = {}
        for key,coef in weights.items():
            x = np.array([r["features"][key] for r in rows])
            d = (x[:,0]-x[:,j])@coef
            wins[key] = (d>0).astype(float)+.5*(d==0)
            measure[key] = stats(wins[key])
        if "ir_dark" in rows[0]:
            d = np.array([r["ir_dark"][0]-r["ir_dark"][j] for r in rows])
            measure["infrared"] = stats((d>0).astype(float)+.5*(d==0))
        for k in ("shuffled","distribution","brightness"):
            measure["texture_minus_"+k] = stats(wins["texture"]-wins[k])
        item["controls"][control] = measure
    return item


def main():
    train,frag,paris = read("1"),read("3"),paris_regions()
    audit_ids = json.loads((OUT/"audit_index.json").read_text())
    reviewed = json.loads((OUT/"audit_selection.json").read_text())["visible_cleft"]
    result = {}
    for size in SIZES:
        donor = [r for r in train if r["size"]==size]
        coefs = {key:fit(donor,key) for key in donor[0]["features"]}
        mixed = {key:fit(donor,key,mixed_controls=True) for key in donor[0]["features"]}
        primary=[r for r in frag if r["size"]==size and not r["named"]]
        target=[r for r in paris if r["size"]==size]
        audited=[frag[audit_ids[str(size)][n-1]] for n in reviewed[str(size)]]
        result[size] = dict(train_pairs=len(donor), frag3=summarize(primary,coefs),
                            frag3_pure=summarize([r for r in primary if r["pure"]],coefs),
                            frag3_yk=summarize([r for r in frag if r["size"]==size and r["named"]],coefs),
                            frag3_reviewed=summarize(audited,coefs),
                            paris4=summarize(target,coefs,True),
                            paris4_pure=summarize([r for r in target if r["pure"]],coefs,True))
        result[size]["mixed_training"] = dict(frag3=summarize(primary,mixed),
                            frag3_yk=summarize([r for r in frag if r["size"]==size and r["named"]],mixed),
                            paris4=summarize(target,mixed,True))
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for size, entry in result.items():
        print(size,"train",entry["train_pairs"])
        for key,r in entry.items():
            if not isinstance(r,dict) or "controls" not in r:
                continue
            print(key,r["pairs"],r["groups"],[(c,*(round(v[k]["rate"],3) for k in
                  ("texture","shuffled","brightness","texture_minus_shuffled")),
                  np.round(v["texture"].get("interval",[]),3).tolist()) for c,v in r["controls"].items()])


if __name__=="__main__":
    main()
