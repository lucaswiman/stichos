"""Move a fine multi-angle scan to a depth inferred from coarse CT returns."""

import json

import numpy as np
import torch
from paris_visible_align import COARSE
from paris_visible_compare import fixed3_input
from plane_angles import NativeSampler
from plane_depth_probe import features
from plane_radar_evaluate import summary
from plane_radar_range_eval import POS, input_fields, train
from plane_radar_scan import DATA, OUT, PITCH, TRAIN, looks
from plane_scale_probe import load_net
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

OFFSETS = np.arange(-4, 5) * 4.8


def coarse_ranges(rows):
    fields, truth, usable = [], [], []
    for row in rows:
        with np.load(DATA / f"{row['name']}_range.npz") as z:
            if not z["valid"].all():
                continue
            arrays = [input_fields(z[k], z["dirs"]) for k in ("ct", "density")]
            fields.append(np.concatenate(arrays, axis=-1))
            truth.append(-z["jitter"])
            usable.append(row)
    x, actual = np.stack(fields), np.stack(truth)
    regions = np.array([r["region"] for r in usable])
    fit = np.array([i for i, r in enumerate(usable) if r["split"] == "calibration"])
    alpha = json.loads((OUT / "range.json").read_text())["fits"]["ct_sheet"]["alpha"]
    target = np.exp(-0.5 * ((POS - actual[:, :, None]) / 14.4) ** 2)
    predicted = POS[train(x, target, fit, alpha).argmax(2)]
    for a, b in GroupKFold(6).split(fit, groups=regions[fit]):
        predicted[fit[b]] = POS[train(x, target, fit[a], alpha)[fit[b]].argmax(2)]
    return usable, predicted, actual


def scan(row, estimated, sampler, net, weights, bias):
    name = row["name"]
    path = DATA / f"{name}_refine.npz"
    if path.exists():
        with np.load(path) as z:
            if np.array_equal(z["estimated"], estimated):
                return
    with (
        np.load(DATA / f"{name}_geometry.npz") as g,
        np.load(DATA / f"{name}_range.npz") as z,
    ):
        centers, axes = (g[k][z["indices"]] for k in ("centers", "axes"))
        jitter = z["jitter"]
    dirs = looks("fine:" + name)[:7]
    distances = np.stack([jitter, jitter + estimated])[:, :, None] + OFFSETS
    xyz = centers[None, :, None] + distances[..., None] * axes[None, :, None, 0] / PITCH
    shape = (*distances.shape, len(dirs))
    centers = np.broadcast_to(xyz[..., None, :], (*shape, 3)).reshape(-1, 3)
    frames = np.broadcast_to(
        (dirs[None] @ axes[:, None])[None, :, None], (*shape, 3, 3)
    )
    raw, valid = sampler.sample(centers, np.eye(3) / PITCH, frames.reshape(-1, 3, 3))
    scores = (
        features(net, fixed3_input(raw), "legacy_joint", "cuda", 96) @ weights + bias
    )
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        estimated=estimated,
        dirs=dirs,
        valid=valid.reshape(shape),
        medium=scores.reshape(shape),
        ct=raw.mean((1, 2, 3)).reshape(shape),
        density=raw[:, 1, 10:14, 10:14].mean((1, 2)).reshape(shape),
    )
    temp.replace(path)


def profile(v, dirs):
    tilt = np.minimum((abs(dirs[:, 0, 0]) * 3).astype(int), 2)
    stats = []
    for k in range(3):
        values = v[..., tilt == k]
        stats.extend([values.mean(-1), values.std(-1)])
    return np.concatenate(stats, axis=-1)


def paired_score(x, fit, alpha=0.3):
    # Training examples come in opposite orders, giving a zero-intercept ranker.
    diff = x[:, 0] - x[:, 1]
    scale = np.sqrt((diff[fit] ** 2).mean(0)).clip(1e-6)
    inp = diff[fit] / scale
    model = Ridge(alpha=alpha * 2 * len(fit), fit_intercept=False)
    model.fit(np.concatenate([inp, -inp]), np.repeat([1, -1], len(fit)))
    return diff @ (model.coef_ / scale)


def winner(scores):
    return (scores > 0).astype(float) + 0.5 * (scores == 0)


def evaluate(rows, estimated, actual, prefix):
    features_by_policy = [[[], []], [[], []]]
    fixed = [[], []]
    keep = []
    for i, row in enumerate(rows):
        with np.load(DATA / f"{row['name']}_refine.npz") as z:
            if not z["valid"].all():
                continue
            keep.append(i)
            for policy in range(2):
                mv = z["medium"][policy]
                fields = [profile(z[k][policy], z["dirs"]) for k in ("ct", "density")]
                features_by_policy[policy][0].append(np.concatenate(fields, axis=-1))
                features_by_policy[policy][1].append(profile(mv, z["dirs"]))
                fixed[policy].append(mv[0].mean() - mv[1].mean())
    rows = [rows[i] for i in keep]
    est, true = estimated[keep], actual[keep]
    fit = np.array([i for i, r in enumerate(rows) if r["split"] == "calibration"])
    test = np.array([i for i, r in enumerate(rows) if r["split"] != "calibration"])
    regions = np.array([rows[i]["region"] for i in test])
    scores = {}
    for p, name in enumerate(("starting_depth", "ct_guided")):
        ca, ma = map(np.stack, features_by_policy[p])
        for k, x in (
            ("ct", ca),
            ("medium", ma),
            ("combined", np.concatenate([ca, ma], axis=-1)),
        ):
            scores[name + "_" + k] = winner(paired_score(x, fit)[test])
        scores[name + "_mean_logit"] = winner(np.array(fixed[p])[test])
    report = {
        "test_windows": len(test),
        "test_regions": len(set(regions)),
        "paired_ranking": {k: summary(v, regions) for k, v in scores.items()},
        "guided_minus_start": {
            k: summary(
                scores["ct_guided_" + k] - scores["starting_depth_" + k], regions
            )
            for k in ("ct", "medium", "combined", "mean_logit")
        },
        "guided_combined_minus_ct": summary(
            scores["ct_guided_combined"] - scores["ct_guided_ct"], regions
        ),
        "depth_mae_um": {
            k: summary(abs(v).mean(1), regions)
            for k, v in (("start", true[test]), ("ct_guided", true[test] - est[test]))
        },
    }
    (OUT / (prefix + "refinement.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report), flush=True)


def main(prefix=""):
    rows = json.loads((OUT / "windows.json").read_text())
    if prefix:
        rows = [r for r in rows if r["split"] == "calibration"] + json.loads(
            (OUT / (prefix + "windows.json")).read_text()
        )
    rows, estimated, actual = coarse_ranges(rows)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    sampler = NativeSampler(COARSE, 80)
    sampler.volume.fetch = True
    net = load_net("medium", TRAIN / "medium_decay_100800.pt", "cuda")
    with np.load(TRAIN / "readout_medium_plateau.npz") as z:
        w, b = z["site_weights"], z["site_bias"]
    for r, est in zip(rows, estimated, strict=True):
        scan(r, est, sampler, net, w, b)
    evaluate(rows, estimated, actual, prefix)


if __name__ == "__main__":
    from plane_radar_scan import cohort_prefix

    main(cohort_prefix())
