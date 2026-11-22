"""Evaluate localization, calibration-only matched profiles, and gradient following."""

import argparse
import json

import numpy as np
from plane_radar_scan import DATA, OUT, SIDE
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


def arrays(rows):
    data = {}
    for row in rows:
        with np.load(DATA / f"{row['name']}_maps.npz") as z:
            for k in z.files:
                data.setdefault(k, []).append(z[k])
        with np.load(DATA / f"{row['name']}_geometry.npz") as z:
            for k in ("ink", "known", "centers"):
                data.setdefault(k, []).append(z[k])
    return {k: np.stack(v) for k, v in data.items()}


def fit_maps(x, y, known, ids, alpha):
    xx = x[ids][known[ids]]
    yy = (
        y[ids]
        - np.sum(y[ids] * known[ids], 1, keepdims=True)
        / known[ids].sum(1, keepdims=True)
    )[known[ids]]
    weights = np.broadcast_to(1 / known[ids].sum(1, keepdims=True), known[ids].shape)[
        known[ids]
    ]
    scale = np.sqrt(np.average(xx**2, axis=0, weights=weights)).clip(1e-6)
    model = Ridge(alpha=alpha * weights.sum(), fit_intercept=False)
    model.fit(xx / scale, yy, sample_weight=weights)
    return model.coef_ / scale


def learn(fields, y, known, regions, train, frozen=None):
    x = np.concatenate([f.reshape(*y.shape, -1) for f in fields], axis=-1)
    x = x - x.mean(1, keepdims=True)
    if frozen is not None:
        return x @ fit_maps(x, y, known, train, frozen["alpha"]), frozen
    cv = {}
    for alpha in (0.001, 0.03, 0.3, 3.0):
        by_region = []
        for fit, val in GroupKFold(6).split(train, groups=regions[train]):
            coef = fit_maps(x, y, known, train[fit], alpha)
            scores = x[train[val]] @ coef
            for region in np.unique(regions[train[val]]):
                aucs = [
                    roc_auc_score(y[i, known[i]], s[known[i]])
                    for i, s in zip(train[val], scores, strict=True)
                    if regions[i] == region
                ]
                by_region.append(np.mean(aucs))
        cv[alpha] = float(np.mean(by_region))
    best = max(cv, key=cv.get)
    return x @ fit_maps(x, y, known, train, best), {
        "alpha": best,
        "cv": cv,
        "calibration_auc": cv[best],
    }


def walking_setup(y, known, xyz):
    actual = cdist(xyz, xyz) * 2.4
    dist = actual[:, known & y].min(1)
    eligible = binary_erosion(
        known.reshape(SIDE, SIDE), structure=np.ones((7, 7))
    ).ravel()
    start = np.flatnonzero(eligible & ~y & (dist < 3.1 * 19.2))
    yy, xx = np.unravel_index(np.arange(len(y)), (SIDE, SIDE))
    neighbors = np.stack(
        [
            np.clip(yy + dy, 0, SIDE - 1) * SIDE + np.clip(xx + dx, 0, SIDE - 1)
            for dy, dx in (
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (-1, 1),
                (1, -1),
                (-1, -1),
            )
        ],
        axis=1,
    )
    prob = y.astype(float)
    for _ in range(3):
        prob = np.where(y, 1.0, prob[neighbors].mean(1))
    return (
        start,
        neighbors,
        actual[np.arange(len(y))[:, None], neighbors].clip(1e-6),
        dist,
        prob,
    )


def metrics(z, y, known, walk):
    valid = z[known]
    target = y[known]
    start, neighbors, distance, dist_to_ink, prob = walk
    peak = np.flatnonzero(known)[np.argmax(valid)]
    out = {
        "auc": roc_auc_score(target, valid),
        "ap": average_precision_score(target, valid),
        "prevalence": float(target.mean()),
        "peak_hit": float(y[peak]),
        "peak_distance_um": dist_to_ink[peak],
        "starts": len(start),
        "walk_hit": None,
        "chance_walk": None,
    }
    if len(start):
        slope = (z[neighbors] - z[:, None]) / distance
        nxt = np.where(
            slope.max(1) > 0,
            neighbors[np.arange(len(z)), slope.argmax(1)],
            np.arange(len(z)),
        )
        pos = start
        hit = np.zeros(len(pos), bool)
        for _ in range(3):
            pos = nxt[pos]
            hit |= y[pos]
        out.update(walk_hit=float(hit.mean()), chance_walk=float(prob[start].mean()))
    return out


def summary(values, regions):
    values = np.array([np.nan if v is None else v for v in values])
    finite = np.isfinite(values)
    if not finite.any():
        return None
    group = np.array(
        [values[(regions == g) & finite].mean() for g in np.unique(regions[finite])]
    )
    boot = np.random.default_rng(28377).choice(group, (10000, len(group))).mean(1)
    return {
        "mean": float(group.mean()),
        "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "regions": len(group),
    }


def main(confirmation=False, bearing=False):
    complete = json.loads((OUT / "coverage.json").read_text())["complete"]
    rows = [
        r
        for r in json.loads((OUT / "windows.json").read_text())
        if r["name"] in complete
    ]
    prefix = "bearing_" if bearing else "confirmation_" if confirmation else ""
    original = {}
    if prefix:
        valid = json.loads((OUT / (prefix + "coverage.json")).read_text())["complete"]
        rows = [r for r in rows if r["split"] == "calibration"] + [
            r
            for r in json.loads((OUT / (prefix + "windows.json")).read_text())
            if r["name"] in valid
        ]
        original = json.loads((OUT / "localization.json").read_text())["learned"]
    a = arrays(rows)
    n = len(rows)
    y, known = (a[k].reshape(n, -1) for k in ("ink", "known"))
    region = np.array([r["region"] for r in rows])
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "calibration"])
    test = np.array([i for i, r in enumerate(rows) if r["split"] != "calibration"])
    specs = {
        "geometry": ["geometry"],
        "direct_ct": [
            "ct_mean_direct_features",
            "ct_std_direct_features",
            "ct_center_direct_features",
        ],
        "sweep_ct": ["ct_mean_profiles", "ct_std_profiles", "ct_center_profiles"],
    }
    fixed = {}
    for s in ("medium", "large"):
        for kind in ("direct", "direct_mean", "backprojection", "filtered", "inverse"):
            fixed[f"{s}_{kind}"] = a[f"{s}_{kind}"]
        for suf in ("", "_scrambled"):
            params = [
                s + suf + k
                for k in ("_profiles", "_inverse", "_backprojection", "_filtered")
            ]
            specs[s + suf + "_sweep"] = params
        specs[s + "_direct_fit"] = [s + "_direct_features"]
        specs[s + "_combined"] = [s + "_direct_features"] + specs[s + "_sweep"]
    specs["ct_and_direct"] = (
        specs["sweep_ct"] + specs["direct_ct"] + specs["medium_direct_fit"]
    )
    specs["ct_and_model"] = specs["ct_and_direct"] + specs["medium_sweep"]
    specs["ct_and_scrambled"] = specs["ct_and_direct"] + specs["medium_scrambled_sweep"]
    for s in ("oracle", "oracle_scrambled"):
        for kind in ("inverse", "backprojection"):
            fixed[s + "_" + kind] = a[s + "_" + kind]
    runs = {}
    learned = {}
    for k, fields in specs.items():
        fixed[k], learned[k] = learn(
            [a[f] for f in fields], y, known, region, train, original.get(k)
        )
    walk = [walking_setup(y[i], known[i], a["centers"][i]) for i in test]
    for k, z in fixed.items():
        m = [metrics(z[i], y[i], known[i], w) for i, w in zip(test, walk, strict=True)]
        runs[k] = {
            "per_window": m,
            "metrics": {
                name: summary([p[name] for p in m], region[test])
                for name in (
                    "auc",
                    "ap",
                    "peak_hit",
                    "peak_distance_um",
                    "walk_hit",
                    "chance_walk",
                    "prevalence",
                )
            },
        }
    comparisons = {}
    for left, right in (
        ("medium_direct", "medium_backprojection"),
        ("medium_direct", "medium_sweep"),
        ("medium_scrambled_sweep", "medium_sweep"),
        ("sweep_ct", "medium_sweep"),
        ("medium_direct_fit", "medium_combined"),
        ("ct_and_direct", "ct_and_model"),
        ("ct_and_scrambled", "ct_and_model"),
        ("large_scrambled_sweep", "large_sweep"),
    ):
        pair = list(
            zip(runs[left]["per_window"], runs[right]["per_window"], strict=True)
        )
        comparisons[right + "_minus_" + left] = {
            m: summary(
                [b[m] - a[m] if b[m] is not None else None for a, b in pair],
                region[test],
            )
            for m in ("auc", "ap", "walk_hit", "peak_hit")
        }
    best = max(
        (
            "medium_direct_fit",
            "medium_sweep",
            "medium_combined",
            "sweep_ct",
            "direct_ct",
            "ct_and_model",
            "ct_and_direct",
        ),
        key=lambda k: learned[k]["calibration_auc"],
    )
    (OUT / (prefix + "localization.json")).write_text(
        json.dumps(
            {
                "learned": learned,
                "heldout": runs,
                "comparisons": comparisons,
                "selected_on_calibration": best,
                "test_windows": [rows[i]["name"] for i in test],
                "calibration_windows": len(train),
                "test_regions": len(set(region[test])),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    np.savez_compressed(
        OUT / (prefix + "heldout_maps.npz"),
        ids=[rows[i]["name"] for i in test],
        ink=y[test],
        known=known[test],
        **{k: v[test] for k, v in fixed.items()},
    )
    print("selected", best, flush=True)
    for k in (
        "medium_direct",
        "medium_backprojection",
        "medium_sweep",
        "medium_scrambled_sweep",
        "sweep_ct",
        "ct_and_model",
        "oracle_inverse",
    ):
        print(
            k,
            {
                m: round(runs[k]["metrics"][m]["mean"], 3)
                for m in ("auc", "ap", "peak_hit", "walk_hit")
            },
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--bearing-test", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.confirmation, args.bearing_test)
