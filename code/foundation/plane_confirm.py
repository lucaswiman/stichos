"""Evaluate locked donor-trained models on a physically distinct rolled scroll with annotated texture."""

import pickle
from collections import defaultdict

import numpy as np
import torch
from plane_probe import CACHE, OUT, infer, load_net, score, write
from plane_rolled_donors import resources
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score


def predictions(tag, x):
    if tag.startswith("rank/"):
        base = tag[5:].rsplit("_", 2)[0]
        state = torch.load(OUT / tag / "model.pt", weights_only=True)
        net = load_net(base)
        net.load_state_dict(state["net"])
        x = x if base.startswith("dual+") else x[:, :3]
        head = torch.nn.Linear(144 * x.shape[1] // 3, 1).cuda()
        head.load_state_dict(state["head"])
        return infer(net, x, np.arange(len(x)), head)
    net = load_net(tag)
    with open(OUT / "probes" / tag / "rolled_surface.pkl", "rb") as f:
        model = pickle.load(f)
    return score(model, infer(net, x[:, :3], np.arange(len(x))))


def bootstrap(segment, tile_values):
    groups = sorted(set(segment))
    rng = np.random.default_rng(63910)
    chosen = rng.integers(len(groups), size=(5000, len(groups)))
    out = np.zeros(5000)
    vals = {}
    for j, g in enumerate(groups):
        w = tile_values[segment == g]
        vals[g] = float(w.mean())
        for k in range(len(groups)):
            mask = chosen[:, k] == j
            out[mask] += w[rng.integers(len(w), size=(int(mask.sum()), len(w)))].mean(1)
    out /= len(groups)
    return {
        "mean": float(np.mean(list(vals.values()))),
        "interval": np.quantile(out, [0.025, 0.975]).tolist(),
        "segments": vals,
    }


def main():
    store = CACHE / "confirmation_0139"
    expected = {seg for _, seg, _, _ in resources(["PHerc0139"])}
    files = sorted(store.glob("PHerc*.npz"))
    assert {p.stem.split("_")[1] for p in files} == expected
    tags = [
        "random",
        "relief_all_31_9600",
        "relief_all_79_9600",
        "rank/dual+relief_wide_31_19200_31_partial",
        "rank/dual+random_31_full",
        "rank/dual+random_31_partial",
    ]
    bytile = defaultdict(list)
    regions, counts, labels = [], [], []
    pred = defaultdict(list)
    for p in files:
        with np.load(p) as d:
            x, y, tile, xy, groove = (d[k] for k in ("x", "y", "tile", "yx", "groove"))
        seg = p.stem.split("_")[1]
        labels.extend(y)
        vals = {tag: predictions(tag, x) for tag in tags}
        for k, v in vals.items():
            pred[k].extend(v)
        for key in np.unique(tile, axis=0):
            here = (tile == key).all(1)
            yes = np.flatnonzero(here & (y == 1))
            no = np.flatnonzero(here & (y == 0) & groove)
            if len(yes) and len(no):
                a, b = linear_sum_assignment(cdist(xy[yes], xy[no]))
                pos, neg = yes[a], no[b]
                for tag, v in vals.items():
                    delta = v[pos] - v[neg]
                    bytile[tag].append(float(np.mean((delta > 0) + 0.5 * (delta == 0))))
                regions.append(seg)
                counts.append(len(a))
    regions = np.array(regions)
    res = {}
    for tag in tags:
        a = np.array(bytile[tag])
        rec = bootstrap(regions, a)
        for ref in (
            "random",
            "rank/dual+random_31_full",
            "rank/dual+random_31_partial",
        ):
            if tag != ref:
                rec["vs_" + ref] = bootstrap(regions, a - bytile[ref])
        rec["ap"] = float(average_precision_score(labels, pred[tag]))
        res[tag] = rec
    write(
        OUT / "confirmation.json",
        {
            "segments": sorted(expected),
            "contributing_segments": sorted(set(regions.tolist())),
            "sites": len(labels),
            "prevalence": float(np.mean(labels)),
            "tiles": len(regions),
            "pairs": sum(counts),
            "models": res,
        },
    )


if __name__ == "__main__":
    main()
