"""Estimate a tangent-plane bearing using signed range differences at known look angles."""

import json

import numpy as np
from plane_radar_evaluate import summary, walking_setup
from plane_radar_reconstruct import CELL, SHAPE, operator
from plane_radar_scan import APERTURES, DATA, OUT, TIMES, generator
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge


def vector_features(sweep, distance, taper, directions, points, tangent):
    # A score derivative is a signed vote along the scan normal. Contrasts between
    # the five scanner positions give an independent lateral vote.
    normals = directions[:, 0]
    sign = np.where(normals[:, 0] >= 0, 1.0, -1.0)
    aperture_vector = APERTURES[:, None, :] - points[None]
    aperture_vector /= np.maximum(
        np.linalg.norm(aperture_vector, axis=-1, keepdims=True), 19.2
    )

    def read(offset):
        idx = (distance + offset - TIMES[0]) / CELL
        j = np.clip(np.floor(idx).astype(int), 0, len(TIMES) - 2)
        f = np.clip(idx - j, 0, 1)
        values = (1 - f) * np.take_along_axis(
            sweep, j, axis=2
        ) + f * np.take_along_axis(sweep, j + 1, axis=2)
        return values, (idx >= 0) & (idx <= len(TIMES) - 1)

    features = []
    tilt = np.minimum((abs(normals[:, 0]) * 3).astype(int), 2)
    for lag in (-19.2, 0, 19.2):
        for step in (9.6, 28.8):
            left, ok_l = read(lag * sign[None, :, None] - step)
            right, ok_r = read(lag * sign[None, :, None] + step)
            for group in range(3):
                good = (taper * ok_l * ok_r)[:, tilt == group]
                norm = good.sum((0, 1))[:, None].clip(1e-6)
                change = (right - left)[:, tilt == group] * good
                vector = np.einsum("abn,bd->nd", change, normals[tilt == group]) / norm
                mid = (left + right)[:, tilt == group] / 2
                centered = mid - (good * mid).sum(0) / good.sum(0).clip(1e-6)
                lateral = (
                    np.einsum("abn,and->nd", centered * good, aperture_vector) / norm
                )
                features.extend(
                    np.einsum("nd,nkd->nk", v, tangent) for v in (vector, lateral)
                )
    return np.stack(features, axis=-1)


def extract(row):
    name = row["name"]
    with (
        np.load(DATA / f"{name}_sweeps.npz") as s,
        np.load(DATA / f"{name}_geometry.npz") as g,
    ):
        if not s["valid"].all():
            return None
        xyz, axes = g["centers"], g["axes"]
        known, y = g["known"].ravel(), g["ink"].ravel()
        dirs, points = s["directions"], s["grid_local"]
        tangent = axes[:, 1:] @ axes[len(xyz) // 2].T
        _, dist, taper = operator(points, dirs)
        starts, neighbors, _, to_ink, chance = walking_setup(y, known, xyz)
        marked = xyz[y & known]
        nearest = marked[cdist(xyz, marked).argmin(1)] - xyz
        target = np.einsum("nd,nkd->nk", nearest, axes[:, 1:])
        target /= np.linalg.norm(target, axis=1, keepdims=True).clip(1e-8)
        delta = xyz[neighbors] - xyz[:, None]
        options = np.einsum("nhd,nkd->nhk", delta, axes[:, 1:])
        options /= np.linalg.norm(options, axis=-1, keepdims=True).clip(1e-8)
        center = np.einsum("nd,nkd->nk", xyz[len(xyz) // 2] - xyz, axes[:, 1:])
        fields = {}
        shift = generator("bearing-control:" + name).integers(
            3, len(TIMES) - 2, size=SHAPE[:2]
        )
        for channel in ("medium", "large", "ct_mean", "ct_center", "ct_std"):
            sweep = s[channel][: np.prod(SHAPE)].reshape(SHAPE)
            fields[channel] = vector_features(sweep, dist, taper, dirs, points, tangent)
            if channel in ("medium", "large"):
                wrong = np.take_along_axis(
                    sweep,
                    (np.arange(len(TIMES)) + shift[:, :, None]) % len(TIMES),
                    axis=2,
                )
                fields[channel + "_scrambled"] = vector_features(
                    wrong, dist, taper, dirs, points, tangent
                )
    return {
        "row": row,
        "fields": fields,
        "starts": starts,
        "neighbors": neighbors,
        "options": options,
        "target": target,
        "center": center,
        "dist": to_ink,
        "chance": chance,
        "ink": y,
        "known": known,
    }


def predict(windows, keys):
    train = [
        w for w in windows if w["row"]["split"] == "calibration" and len(w["starts"])
    ]
    counts = {}
    for w in train:
        region = w["row"]["region"]
        counts[region] = 1 + counts.get(region, 0)

    def matrix(w):
        return np.concatenate([w["fields"][k] for k in keys], axis=-1)

    features = np.concatenate(
        [matrix(w)[w["starts"]].reshape(2 * len(w["starts"]), -1) for w in train]
    )
    target = np.concatenate([w["target"][w["starts"]].ravel() for w in train])
    weight = np.concatenate(
        [
            np.full(
                2 * len(w["starts"]),
                1 / (2 * len(w["starts"]) * counts[w["row"]["region"]]),
            )
            for w in train
        ]
    )
    scale = np.sqrt(np.average(features**2, axis=0, weights=weight)).clip(1e-6)
    model = Ridge(alpha=0.3 * weight.sum(), fit_intercept=False).fit(
        features / scale, target, sample_weight=weight
    )
    return [matrix(w) @ (model.coef_ / scale) for w in windows]


def evaluate(w, vector):
    starts = w["starts"]
    if not len(starts):
        return {
            "hit": None,
            "first_gain": None,
            "gain_over_random": None,
            "hit_over_random": None,
            "cosine": None,
        }
    alignment = np.einsum("nk,nhk->nh", vector, w["options"])
    nxt = w["neighbors"][np.arange(len(vector)), alignment.argmax(1)]
    nxt = np.where(np.linalg.norm(vector, axis=1) > 1e-9, nxt, np.arange(len(vector)))
    pos = nxt[starts]
    gain = w["dist"][starts] - w["dist"][pos]
    random_gain = w["dist"][starts] - w["dist"][w["neighbors"][starts]].mean(1)
    success = w["ink"][pos]
    for _ in range(2):
        pos = nxt[pos]
        success = success | w["ink"][pos]
    unit = vector / np.linalg.norm(vector, axis=1, keepdims=True).clip(1e-8)
    return {
        "hit": float(success.mean()),
        "first_gain": float(gain.mean()),
        "gain_over_random": float((gain - random_gain).mean()),
        "hit_over_random": float((success - w["chance"][starts]).mean()),
        "cosine": float((unit[starts] * w["target"][starts]).sum(1).mean()),
    }


def main():
    rows = [
        r
        for f in ("windows.json", "confirmation_windows.json", "bearing_windows.json")
        for r in json.loads((OUT / f).read_text())
    ]
    windows = [w for r in rows if (w := extract(r)) is not None]
    # Both checkpoints contribute to the primary policy with no test-dependent weights.
    specs = {
        "model": ["medium", "large"],
        "scrambled": ["medium_scrambled", "large_scrambled"],
        "ct": ["ct_mean", "ct_center", "ct_std"],
    }
    predictions = {k: predict(windows, v) for k, v in specs.items()}
    predictions["center"] = [w["center"] for w in windows]
    report = {}
    for split in ("test", "confirmation", "bearing_test"):
        idx = [i for i, w in enumerate(windows) if w["row"]["split"] == split]
        regions = np.array([windows[i]["row"]["region"] for i in idx])
        group = {
            "windows": len(idx),
            "regions": len(set(regions)),
            "eligible_starts": sum(len(windows[i]["starts"]) for i in idx),
        }
        per = {}
        for k, vectors in predictions.items():
            per[k] = [evaluate(windows[i], vectors[i]) for i in idx]
            group[k] = {m: summary([p[m] for p in per[k]], regions) for m in per[k][0]}
        for ref in ("ct", "scrambled", "center"):
            group["model_minus_" + ref] = {
                m: summary(
                    [
                        a[m] - b[m] if a[m] is not None else None
                        for a, b in zip(per["model"], per[ref], strict=True)
                    ],
                    regions,
                )
                for m in ("hit", "first_gain", "cosine")
            }
        report[split] = group
        if split == "bearing_test":
            np.savez_compressed(
                OUT / "bearing_test_vectors.npz",
                ids=[windows[i]["row"]["name"] for i in idx],
                vectors=np.stack([predictions["model"][i] for i in idx]),
            )
    (OUT / "bearings.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for s, group in report.items():
        print(
            s,
            group["eligible_starts"],
            group["model"]["hit"],
            group["model"]["hit_over_random"],
        )


if __name__ == "__main__":
    main()
