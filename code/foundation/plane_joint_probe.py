"""Frozen ink transfer after matched single- and dual-objective CT pretraining."""

import argparse
import json

import numpy as np
import torch
from extended_texture_sites import RUN as PARIS_PLAN
from plane_conditional import fit, material_pairs, tile_values
from plane_joint import ARMS, OUT
from plane_probe import CACHE, infer, probe, score
from plane_ssl import PlaneEncoder, init
from plane_texture_control import summary
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score


def donors():
    xs, ys, owners = [], [], []
    for p in sorted((CACHE / "rolled_donors").glob("PHerc*.npz")):
        with np.load(p) as d:
            x, y = d["x"][:, :3], d["y"]
        xs.append(x)
        ys.extend(y)
        owners.extend([p.stem.split("_")[0]] * len(y))
    return np.concatenate(xs), np.array(ys), np.array(owners)


def material(d, p, training):
    _obj, seg = p.stem.split("_")
    cov = d["material"] if training else np.load(p.parent / f"{seg}_material.npy")
    cov = cov / np.maximum(1e-5, cov.std(0))
    pairs, tiles = material_pairs(d["y"], d["tile"], d["yx"], d["groove"], cov, p.stem)
    return np.asarray(pairs, dtype=int).reshape(-1, 2), np.array(tiles, dtype=str)


def strict_donors():
    xs, pairs, blocks, groups = [], [], [], []
    offset = 0
    for p in sorted((CACHE / "conditional_donors").glob("PHerc*.npz")):
        with np.load(p) as d:
            ij, tiles = material(d, p, True)
            if not len(ij):
                continue
            ids, ix = np.unique(ij, return_inverse=True)
            xs.append(d["x"][ids, :3])
        pairs.extend(ix.reshape(-1, 2) + offset)
        offset += len(ids)
        blocks.extend(tiles)
        groups.extend([p.stem.split("_")[0]] * len(ij))
    assert len(pairs) == 10896
    return np.concatenate(xs), np.array(pairs), np.array(blocks), np.array(groups)


def hist_pairs(d, hist, stem):
    y, t, q, g = (d[k] for k in ("y", "tile", "yx", "groove"))
    pairs, blocks = [], []
    for tile in np.unique(t, axis=0):
        here = (t == tile).all(1)
        ink = np.flatnonzero(here & (y == 1))
        neg = np.flatnonzero(here & (y == 0) & g)
        if not len(ink) or not len(neg):
            continue
        gap = np.abs(hist[ink, None] - hist[neg])
        good = gap <= 0.1
        a, b = linear_sum_assignment((~good) * 10000 + cdist(q[ink], q[neg]) + gap)
        keep = good[a, b]
        pairs.extend(zip(ink[a[keep]], neg[b[keep]]))
        blocks.extend([f"{stem}_{tile[0]}_{tile[1]}"] * int(keep.sum()))
    return np.array(pairs, dtype=int).reshape(-1, 2), np.array(blocks, dtype=str)


def specimen(obj, histogram):
    directory = CACHE / ("confirmation_0139" if obj == "PHerc0139" else obj)
    xs, labels = [], []
    pairs = {key: [] for key in ("material", "histogram")}
    blocks = {key: [] for key in pairs}
    offset = 0
    for p in sorted(directory.glob("PHerc*.npz")):
        with np.load(p) as d:
            x = d["x"][:, :3]
            labels.extend(d["y"])
            hist = score(histogram, summary(x))
            for name, (ij, tiles) in (
                ("material", material(d, p, False)),
                ("histogram", hist_pairs(d, hist, p.stem)),
            ):
                pairs[name].extend(ij + offset)
                blocks[name].extend(tiles)
        offset += len(x)
        xs.append(x)
    matches = {k: (np.array(v), np.array(blocks[k])) for k, v in pairs.items()}
    return np.concatenate(xs), np.array(labels), matches


def paris4():
    plan = json.loads((PARIS_PLAN / "sites.json").read_text())["tiles"]
    excluded = {
        r["tile"]
        for r in json.loads((PARIS_PLAN / "overlap.json").read_text())["matches"]
    }
    xs, tiles = [], []
    for row in plan:
        if (
            row["segment"][-4:] not in ("1619", "3852", "5351")
            or row["tile"] in excluded
        ):
            continue
        with np.load(CACHE / "paris_crackle" / (row["tile"] + ".npz")) as d:
            good = d["known"].reshape(3, -1, 2)[0].all(1)
            data = d["x"]
            centered = data[: len(data) // 3, :3].reshape(-1, 2, 3, 24, 24)
            xs.append(centered[good].reshape(-1, 3, 24, 24))
            tiles.extend([f"Paris4_{row['tile']}"] * int(good.sum()))
    assert len(tiles) == 861
    return np.concatenate(xs), np.asarray(tiles)


def wins(d, tiles):
    names, v = tile_values((d > 0) + 0.5 * (d == 0), tiles)
    return dict(zip(names.tolist(), v.tolist(), strict=True))


def features(net, x):
    return infer(net, x, np.arange(len(x)))


def evaluate(net, standard, strict, tests, paris):
    x, y, obj = standard
    f = features(net, x)
    model = probe(f, y, obj)
    x, ij, t, w = strict
    raw = features(net, x)
    diff = raw[ij[:, 0]] - raw[ij[:, 1]]
    cv = {}
    for c in (0.001, 0.01, 0.1, 1.0):
        folds = []
        for group in np.unique(w):
            train = w != group
            beta = fit(diff[train], w[train], t[train], c)
            folds.append(tile_values(diff[~train] @ beta > 0, t[~train])[1].mean())
        cv[c] = float(np.mean(folds))
    c = max(cv, key=cv.get)
    beta = fit(diff, w, t, c)
    result = {}
    for name, (x, label, matches) in tests.items():
        f = features(net, x)
        pred = score(model, f)
        scores = {}
        for kind, (ij, tiles) in matches.items():
            delta = (
                (f[ij[:, 0]] - f[ij[:, 1]]) @ beta
                if kind == "material"
                else pred[ij[:, 0]] - pred[ij[:, 1]]
            )
            scores[kind] = {"pairs": len(ij), "tiles": wins(delta, tiles)}
        result[name] = dict(
            ap=float(average_precision_score(label, pred)),
            positives=int(label.sum()),
            sites=len(label),
            **scores,
        )
    x, tiles = paris
    pred = score(model, features(net, x)).reshape(-1, 2)
    result["Paris4"] = {
        "hard": {"pairs": len(pred), "tiles": wins(pred[:, 0] - pred[:, 1], tiles)}
    }
    return {"specimens": result, "donor_c": c, "donor_cv": cv}


def main(args):
    seed = args.seed
    standard = donors()
    strict = strict_donors()
    histogram = probe(summary(standard[0]), standard[1], standard[2])
    tests = {
        k: specimen(k, histogram) for k in ("PHerc0139", "PHerc0009B", "PHerc0500P2")
    }
    paris = paris4()
    counts = {
        k: [len(test[2][key][0]) for key in ("material", "histogram")]
        for k, test in tests.items()
    }
    assert counts == {
        "PHerc0139": [690, 2422],
        "PHerc0009B": [120, 609],
        "PHerc0500P2": [137, 555],
    }
    folder = OUT / f"seed_{seed}"
    for step in args.steps:
        for arm in ("random",) if step == 0 else ARMS:
            dest = folder / f"ink_{arm}_{step}.json"
            if dest.is_file():
                continue
            init(seed)
            net = PlaneEncoder().cuda().eval()
            net.equalize = False
            net.use_error = False
            if step:
                net.load_state_dict(
                    torch.load(folder / f"{arm}_{step}.pt", weights_only=True)
                )
            result = evaluate(net, standard, strict, tests, paris)
            part = dest.with_suffix(".tmp")
            part.write_text(json.dumps(result, allow_nan=False))
            part.replace(dest)
            print(seed, arm, step, result["donor_cv"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[0, 9600, 19200],
        choices=(0, 9600, 19200),
    )
    main(p.parse_args())
