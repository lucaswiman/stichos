"""Refit on transformed donor patches to check what spatial information the ink readout uses."""

import numpy as np
from plane_confirm import bootstrap
from plane_probe import CACHE, OUT, infer, load_net, probe, score, write
from plane_rolled_donors import STORE
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def scramble(x, size, seed):
    # The same permutation across depths preserves each voxel's normal intensity profile.
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    for i, a in enumerate(x):
        b = (
            a.reshape(3, 24 // size, size, 24 // size, size)
            .transpose(1, 3, 0, 2, 4)
            .reshape(-1, 3, size * size)
        )
        perm = rng.random((len(b), 1, size * size)).argsort(2)
        blocks = np.take_along_axis(b, perm, axis=2)
        out[i] = (
            blocks.reshape(24 // size, 24 // size, 3, size, size)
            .transpose(2, 0, 3, 1, 4)
            .reshape(a.shape)
        )
    return out


def summary(x):
    out = []
    for a in np.array_split(x, max(1, len(x) // 500)):
        areas = [a[:, :, 9:15, 9:15], a[:, :, 6:18, 6:18], a]
        parts = []
        for v in areas:
            flat = v.astype("float32").reshape(len(v), 3, -1)
            parts.extend((flat.mean(2), flat.std(2)))
            parts.append(
                np.quantile(flat, [0.1, 0.25, 0.5, 0.75, 0.9], axis=2)
                .transpose(1, 0, 2)
                .reshape(len(v), -1)
            )
        out.append(np.concatenate(parts, 1))
    return np.concatenate(out)


def features(net, x, kind, seed):
    x = x[:, :3]
    if kind == "histogram":
        return summary(x)
    if kind in ("shuffle4", "shuffle24"):
        x = scramble(x, int(kind.removeprefix("shuffle")), seed)
    return infer(net, x, np.arange(len(x)))


def main():
    kinds = ("intact", "shuffle4", "shuffle24", "histogram")
    net = load_net("relief_all_31_9600")
    bank = {k: [] for k in kinds}
    labels, groups = [], []
    for i, p in enumerate(sorted(STORE.glob("PHerc*.npz"))):
        with np.load(p) as d:
            x, y = d["x"], d["y"]
        for kind in kinds:
            bank[kind].append(features(net, x, kind, 1118 + i))
        labels.extend(y)
        groups.extend([p.stem.split("_")[0]] * len(y))
    models = {
        k: probe(np.concatenate(bank[k]), np.array(labels), np.array(groups))
        for k in kinds
    }
    tiles = {k: [] for k in kinds}
    segs = []
    for i, p in enumerate(sorted((CACHE / "confirmation_0139").glob("PHerc*.npz"))):
        with np.load(p) as d:
            x, y, xy, t, g = (d[k] for k in ("x", "y", "yx", "tile", "groove"))
        preds = {k: score(models[k], features(net, x, k, 6320 + i)) for k in kinds}
        for key in np.unique(t, axis=0):
            ok = (t == key).all(1)
            pos = np.flatnonzero(ok & (y == 1))
            neg = np.flatnonzero(ok & (y == 0) & g)
            if not len(pos) or not len(neg):
                continue
            a, b = linear_sum_assignment(cdist(xy[pos], xy[neg]))
            for k, v in preds.items():
                diff = v[pos[a]] - v[neg[b]]
                tiles[k].append(float(np.mean((diff > 0) + 0.5 * (diff == 0))))
            segs.append(p.stem.split("_")[1])
    segs = np.array(segs)
    result = {}
    for k, v in tiles.items():
        v = np.array(v)
        result[k] = bootstrap(segs, v)
        result[k]["intact_minus_control"] = bootstrap(
            segs, np.array(tiles["intact"]) - v
        )
    write(OUT / "texture_controls.json", result)


if __name__ == "__main__":
    main()
