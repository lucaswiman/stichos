"""Paired native-resolution diagnostic using archived Paris 4 weak deposit scores."""

import json

import numpy as np
from ct_cubes import DATA, ROOT, Grid
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PITCH = (2.4, 4.8, 9.6)
OUT = ROOT / "outputs/foundation/plane_label_transfer"


def sites(target, density, rng):
    # Reserve the full 3-cell patch plus a displacement of eight cells for both controls.
    valid = np.zeros_like(target, dtype=bool)
    valid[1:-1, 1:-1, 9:-9] = True
    pos = np.argwhere(valid & (target >= 205))
    neg = np.argwhere(valid & (target <= 20))
    if not len(pos) or not len(neg):
        return np.empty((0, 2, 3), dtype=int)
    tree = cKDTree(neg)
    used, pairs = set(), []
    for point in rng.permutation(pos):
        neighbors = tree.query_ball_point(point, 8.0)
        candidates = np.asarray([j for j in neighbors if j not in used], dtype=int)
        if not len(candidates):
            continue
        coords = neg[candidates]
        gap = np.abs(
            density[tuple(coords.T)].astype(float) - float(density[tuple(point)])
        )
        near = np.linalg.norm(coords - point, axis=1)
        keep = (gap <= 2.0) & (near >= 3.0)
        if keep.any():
            # Closest eligible unused low-score location, with an intensity term for ties.
            j = candidates[keep][np.argmin(near[keep] + 0.001 * gap[keep])]
            pairs.append((point, neg[j]))
            used.add(j)
        if len(pairs) == 48:
            break
    return np.asarray(pairs, dtype=int).reshape(-1, 2, 3)


def features(cube, coords, factor):
    # Exact fixed support: each patch covers 28.8 µm on a side, centered on a teacher cell.
    resolution = 4 // factor
    size = 3 * resolution
    values = (
        cube
        if factor == 1
        else cube.reshape(
            192 // factor, factor, 192 // factor, factor, 192 // factor, factor
        ).mean((1, 3, 5))
    )
    offset = np.arange(size) - resolution
    index = coords[:, :, None] * resolution + offset
    z, y, x = index.transpose(1, 0, 2)
    patch = values[
        z[:, :, None, None], y[:, None, :, None], x[:, None, None, :]
    ].astype(np.float32)
    flat = patch.reshape(len(patch), -1)
    center = patch[
        :,
        resolution : 2 * resolution,
        resolution : 2 * resolution,
        resolution : 2 * resolution,
    ]
    parts = [flat.mean(1), flat.std(1), center.mean((1, 2, 3))]
    parts.extend(np.quantile(flat, [0.1, 0.5, 0.9], axis=1))
    # Rotation-invariant ordering of absolute gradient strengths along the three scanner axes.
    gradients = [np.abs(np.diff(patch, axis=ax)).mean((1, 2, 3)) for ax in (1, 2, 3)]
    parts.extend(np.sort(gradients, axis=0))
    return np.stack(parts, axis=-1)


def run():
    with np.load(DATA / "deposits.npz") as data:
        coarse, target, origins = (data[k] for k in ("ct", "target", "origins"))
    order = np.argsort(origins[:, 0], kind="stable")
    threshold = origins[order[int(0.8 * len(order))], 0]
    # Hold out the upper z slab, leaving a physical gap between training and test cubes.
    training = origins[:, 0] + 48 + 16 <= threshold
    testing = origins[:, 0] >= threshold
    bank = Grid(ROOT / "data/s2_ct")
    rows = []
    for i in np.flatnonzero(training | testing):
        pairs = sites(target[i], coarse[i], np.random.default_rng(27019 + i))
        if not len(pairs):
            continue
        lo = origins[i] * 4
        cube = bank.box(lo, lo + 192)
        assert cube is not None
        check = np.rint(cube.reshape(48, 4, 48, 4, 48, 4).mean((1, 3, 5))).astype(
            np.uint8
        )
        np.testing.assert_array_equal(coarse[i], check)
        xy = pairs.reshape(-1, 3)
        shifts = (0, -8, 8) if testing[i] else (0,)
        data = {}
        for factor, pitch in zip((1, 2, 4), PITCH, strict=True):
            for shift in shifts:
                f = features(cube, xy + [0, 0, shift], factor).reshape(
                    len(pairs), 2, -1
                )
                data[pitch, shift] = f[:, 0] - f[:, 1]
        rows.append((i, data))
    train = [d for i, d in rows if training[i]]
    test = [d for i, d in rows if testing[i]]
    rng = np.random.default_rng(65094)
    ids = rng.integers(len(test), size=(5000, len(test)))
    scores = {}
    for pitch in PITCH:
        x = np.concatenate([d[pitch, 0] for d in train])
        weight = np.concatenate(
            [np.full(len(d[pitch, 0]), 1.0 / len(d[pitch, 0])) for d in train]
        )
        weight *= len(weight) / weight.sum()
        # Sign-paired differences cancel the intercept. Fit preprocessing only on the training slab.
        samples = np.concatenate([x, -x])
        model = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(C=0.01, fit_intercept=False),
        )
        model.fit(
            samples,
            np.repeat([1, 0], len(x)),
            logisticregression__sample_weight=np.tile(weight, 2),
        )
        for shift in (0, -8, 8):
            per_cube = []
            for d in test:
                p = model.decision_function(d[pitch, shift])
                per_cube.append(np.mean((p > 0) + 0.5 * (p == 0)))
            scores[pitch, shift] = np.array(per_cube)

    def estimate(v):
        return {
            "mean": float(v.mean()),
            "ci": np.quantile(v[ids].mean(1), [0.025, 0.975]).tolist(),
        }

    result = {
        "train_cubes": len(train),
        "test_cubes": len(test),
        "z_cut_label_grid": int(threshold),
        "train_pairs": sum(len(d[2.4, 0]) for d in train),
        "test_pairs": sum(len(d[2.4, 0]) for d in test),
        "scores": {},
        "fine_minus_coarse": estimate(scores[2.4, 0] - scores[9.6, 0]),
    }
    for pitch in PITCH:
        s = scores[pitch, 0]
        shifts = (scores[pitch, -8] + scores[pitch, 8]) / 2
        result["scores"][pitch] = {
            "aligned": estimate(s),
            "shifted": estimate(shifts),
            "aligned_minus_shifted": estimate(s - shifts),
        }
    OUT.mkdir(exist_ok=True)
    (OUT / "deposit_resolution.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run()
