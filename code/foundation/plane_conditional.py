"""Train and evaluate ink readouts using only within-tile pairs matched on four material statistics."""

from collections import defaultdict

import numpy as np
import torch
from plane_confirm import bootstrap
from plane_probe import CACHE, OUT, infer, load_net, write
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression


def material_pairs(y, t, xy, g, cov, stem):
    pairs = []
    blocks = []
    for key in np.unique(t, axis=0):
        m = (t == key).all(1)
        p = np.flatnonzero(m & (y == 1))
        n = np.flatnonzero(m & (y == 0) & g)
        if not len(p) or not len(n):
            continue
        diff = np.abs(cov[p, None] - cov[n])
        ok = (diff <= 0.5).all(2)
        a, b = linear_sum_assignment(
            (~ok) * 10000 + diff.sum(2) + cdist(xy[p], xy[n]) / 100
        )
        a, b = a[ok[a, b]], b[ok[a, b]]
        pairs.extend(zip(p[a], n[b]))
        blocks.extend([f"{stem}_{key[0]}_{key[1]}"] * len(a))
    return pairs, blocks


def representation(path, net, training):
    with np.load(path) as d:
        y, t, xy, g = (d[k] for k in ("y", "tile", "yx", "groove"))
        cov = (
            d["material"]
            if training
            else np.load(path.parent / (path.stem.split("_")[1] + "_material.npy"))
        )
        cov = cov / np.maximum(cov.std(0), 1e-5)
        pairs, blocks = material_pairs(y, t, xy, g, cov, path.stem)
        if not pairs:
            return None
        indices, ix = np.unique(pairs, return_inverse=True)
        x = d["x"][indices, :3]
    f = infer(net, x, np.arange(len(x)))
    both = f[ix.reshape(-1, 2)]
    return both[:, 0] - both[:, 1], np.array(blocks)


def read(store, net, training):
    values, tiles, owners, segments = [], [], [], []
    for p in sorted(store.glob("PHerc*.npz")):
        r = representation(p, net, training)
        if r is None:
            continue
        v, t = r
        values.append(v)
        tiles.extend(t)
        owners.extend([p.stem.split("_")[0]] * len(v))
        segments.extend([p.stem.split("_")[1]] * len(v))
    return np.concatenate(values), np.array(tiles), np.array(owners), np.array(segments)


def fit(d, w, t, c):
    # Equal total weight per donor, then per contributing tile. Pair differences cancel the intercept.
    scale = np.maximum(np.sqrt((d * d).mean(0)), 1e-5)
    weights = np.empty(len(d))
    for g in np.unique(w):
        keep = w == g
        _, index, counts = np.unique(t[keep], return_inverse=True, return_counts=True)
        weights[keep] = 1 / (len(counts) * counts[index])
    weights *= len(d) / weights.sum()
    x = np.concatenate([d, -d]) / scale
    y = np.repeat([1, 0], len(d))
    m = LogisticRegression(C=c, fit_intercept=False, max_iter=500).fit(
        x, y, sample_weight=np.tile(weights, 2)
    )
    return m.coef_[0] / scale


def tile_values(wins, t):
    keys, idx = np.unique(t, return_inverse=True)
    return keys, np.bincount(idx, weights=wins) / np.bincount(idx)


def main():
    tags = (
        "randomrank_31_0",
        "random",
        "random_79_0",
        "topology_all_31_9600",
        "topology_all_79_19200",
        "relief_all_31_9600",
        "relief_all_79_9600",
    )
    records = defaultdict(dict)
    controls = {}
    for tag in tags:
        net = load_net(tag)
        d, t, w, _ = read(CACHE / "conditional_donors", net, True)
        cv = {}
        for c in (0.001, 0.01, 0.1, 1):
            folds = []
            for g in np.unique(w):
                k = w != g
                beta = fit(d[k], w[k], t[k], c)
                folds.append(tile_values((d[~k] @ beta) > 0, t[~k])[1].mean())
            cv[c] = float(np.mean(folds))
        best = max(cv, key=cv.get)
        beta = fit(d, w, t, best)
        if tag == "relief_all_31_9600":
            head = {
                "weight": torch.tensor(beta[None], dtype=torch.float32),
                "bias": torch.zeros(1),
            }
            torch.save(
                {
                    "net": {k: v.cpu() for k, v in net.state_dict().items()},
                    "head": head,
                    "rank_input": False,
                },
                OUT / "rolled_material_matched.pt",
            )
        for obj in ("PHerc0139", "PHerc0009B", "PHerc0500P2"):
            store = CACHE / ("confirmation_0139" if obj == "PHerc0139" else obj)
            v, tiles, _, _segments = read(store, net, False)
            delta = v @ beta
            keys, wins = tile_values((delta > 0) + 0.5 * (delta == 0), tiles)
            group = np.array([k.split("_")[1] for k in keys])
            rec = bootstrap(group, wins)
            if tag.startswith("random"):
                controls[(obj, tag)] = wins
            else:
                reference = (
                    "randomrank_31_0"
                    if tag.startswith("topology")
                    else ("random_79_0" if "_79_" in tag else "random")
                )
                rec["reference"] = reference
                rec["vs_random"] = bootstrap(group, wins - controls[(obj, reference)])
            rec.update(
                train_pairs=len(d),
                test_pairs=len(v),
                tiles=len(keys),
                best_C=best,
                donor_validation=cv,
            )
            records[obj][tag] = rec
        print(tag, len(d), best, cv, flush=True)
    write(OUT / "conditional_training.json", records)


if __name__ == "__main__":
    main()
