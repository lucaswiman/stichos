"""Test rolled ink discrimination after matching the donor-trained histogram readout within tiles."""

import numpy as np
from plane_confirm import bootstrap, predictions
from plane_probe import CACHE, OUT, probe, score, write
from plane_rolled_donors import STORE
from plane_texture_control import summary
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def main(tags, store="confirmation_0139", destination="histogram_matched.json"):
    vals, labels, groups = [], [], []
    for p in sorted(STORE.glob("PHerc*.npz")):
        with np.load(p) as data:
            x, y = data["x"][:, :3], data["y"]
        vals.append(summary(x))
        labels.extend(y)
        groups.extend([p.stem.split("_")[0]] * len(x))
    model = probe(np.concatenate(vals), np.array(labels), np.array(groups))
    alltags = ["histogram", *tags]
    wins = {arm: {k: [] for k in alltags} for arm in ("spatial", "histogram_matched")}
    info = {arm: {"groups": [], "n": 0} for arm in wins}
    for p in sorted((CACHE / store).glob("PHerc*.npz")):
        with np.load(p) as d:
            x, y, t, g, q = (d[k] for k in ("x", "y", "tile", "groove", "yx"))
        f = summary(x[:, :3])
        sv = {"histogram": score(model, f)}
        sv.update({k: predictions(k, x) for k in tags})
        for tile in np.unique(t, axis=0):
            here = (t == tile).all(1)
            ink = np.flatnonzero(here & (y == 1))
            bare = np.flatnonzero(here & (y == 0) & g)
            if not len(ink) or not len(bare):
                continue
            dist = cdist(q[ink], q[bare])
            gap = np.abs(sv["histogram"][ink, None] - sv["histogram"][bare])
            for arm in wins:
                if arm == "spatial":
                    a, b = linear_sum_assignment(dist)
                else:
                    # A 0.1 logit caliper on the donor-only histogram score.
                    # Minimize failed matches first, then distance for qualified pairs.
                    good = gap <= 0.1
                    a, b = linear_sum_assignment((~good) * 10000 + dist + gap)
                    keep = good[a, b]
                    a, b = a[keep], b[keep]
                if not len(a):
                    continue
                for k, v in sv.items():
                    diff = v[ink[a]] - v[bare[b]]
                    wins[arm][k].append(float(np.mean((diff > 0) + 0.5 * (diff == 0))))
                info[arm]["groups"].append(p.stem.split("_")[1])
                info[arm]["n"] += len(a)
    res = {}
    for arm, v in wins.items():
        g = np.array(info[arm]["groups"])
        res[arm] = {"pairs": info[arm]["n"], "tiles": len(g), "models": {}}
        for tag, a in v.items():
            row = bootstrap(g, np.array(a))
            for ref in ("histogram", "randomrank_31_0", "randomrank_79_0"):
                if ref in v and ref != tag:
                    row["vs_" + ref] = bootstrap(g, np.array(a) - v[ref])
            res[arm]["models"][tag] = row
    write(OUT / destination, res)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
