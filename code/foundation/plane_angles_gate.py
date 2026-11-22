"""Test a fixed oblique-view veto on separate raw CT regions and off-surface controls."""

import json

import numpy as np
import torch
from paris_empty import measure
from paris_visible_align import (
    COARSE,
    DEPTH,
    LocalVolume,
    catalogue,
    grid,
    open_volume,
    xy_axis,
)
from paris_visible_compare import match_pairs
from plane_angles import ARMS, GAPS, OUT, VIEWS, extract, score
from plane_angles_report import pair_results


def gaps(rows):
    volume = open_volume(catalogue()[COARSE], COARSE)
    cut = json.loads(GAPS.with_name("results.json").read_text())["calibration"][
        "coarse"
    ]["threshold"]
    xy = xy_axis(80)
    records = []
    for row in rows:
        center = np.array(row["xyz_coarse"])
        axes = np.array(row["tangent_frame_dyx"])
        bounds = grid(center, axes, [-116, 116], [-96, 96], [-96, 96]).reshape(-1, 3)
        local = LocalVolume(volume, bounds.min(0), bounds.max(0))
        surface = grid(center, axes, DEPTH, xy, xy)
        for dz in (-96, -48, 48, 96):
            delta = dz * axes[0] / 2.4
            q = surface + delta
            if not local.valid(q).all():
                continue
            observed = measure(local.sample(q), 2.4, cut)
            if observed is None or observed[1][1] > 0.05:
                continue
            records.append(
                {
                    "site_id": f"{row['site_id']},{dz}",
                    "region": row["region"],
                    "xyz_coarse": (center + delta).tolist(),
                    "tangent_frame_dyx": axes.tolist(),
                    "occupancy": float(observed[1][1]),
                }
            )
    return records


def arm(raw, name):
    start = 1 + ARMS.index(name) * VIEWS
    return raw[:, start : start + VIEWS].mean(1)


def call_interval(values, reference, groups):
    delta = values.astype(float) - reference
    blocks = np.unique(groups)
    if not len(blocks):
        return None
    sums = np.array([delta[groups == block].sum() for block in blocks])
    counts = np.array([(groups == block).sum() for block in blocks])
    draw = np.random.default_rng(73002).integers(len(blocks), size=(20000, len(blocks)))
    samples = sums[draw].sum(1) / counts[draw].sum(1)
    return {
        "delta": float(delta.mean()),
        "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        "represented_regions": len(blocks),
    }


def test(size, key, controls):
    training = np.load(OUT / f"new_regions_{size}.npz")
    labels = {
        r["site_id"]: r["label"]
        for r in json.loads((OUT / "new_regions.json").read_text())
    }
    fit = training["new_regions"][[labels[k] == 1 for k in training["new_regions_ids"]]]
    # Allow 90% of marked calibration positives through the material gate.
    veto = np.quantile(arm(fit, "cone45"), 0.1)

    def classify(raw, method):
        if method == "canonical":
            return raw[:, 0]
        if method == "veto_then_canonical":
            return np.where(arm(raw, "cone45") >= veto, raw[:, 0], -1e6)
        return arm(raw, method)

    data = np.load(OUT / f"holdout_{size}.npz")
    raw = data["holdout"]
    ids = data["holdout_ids"]
    pairs, regions, excluded = match_pairs(key, ids.tolist(), np.isfinite(raw).all(1))
    lower = np.load(OUT / f"holdout_gap_{size}.npz")
    gap = lower["holdout_gap"]
    np.testing.assert_array_equal(
        lower["holdout_gap_ids"], [r["site_id"] for r in controls]
    )
    occ = np.array([r["occupancy"] for r in controls])
    gap_regions = np.array([r["region"] for r in controls])
    known = np.isfinite(gap).all(1)
    output = {
        "veto_logit": float(veto),
        "excluded_pairs": excluded,
        "pairs": len(pairs),
        "regions": len(set(regions)),
        "gap_attempts": 4 * len(key),
        "empty": int((known & (occ == 0)).sum()),
        "near_empty": int((known & (occ > 0)).sum()),
        "missing_gap_views": int((~known).sum()),
        "methods": {},
    }
    for method in ("canonical", *ARMS, "veto_then_canonical"):
        x, z = classify(raw, method), classify(gap, method)
        cal = classify(fit, method)
        cuts = {"original": 0.0, "half_recall": float(np.median(cal))}
        result = {"ranking": pair_results(x[None], raw[:, 0][None], pairs, regions)}
        for name, cut in cuts.items():
            ref_cut = 0.0 if name == "original" else np.median(fit[:, 0])
            near = known & (occ > 0)
            result[name] = {
                "threshold": cut,
                "calibration_calls": int((cal >= cut).sum()),
                "ink": int((x[pairs[:, 0]] >= cut).sum()),
                "bare": int((x[pairs[:, 1]] >= cut).sum()),
                "empty": int((z[known & (occ == 0)] >= cut).sum()),
                "near_empty": int((z[known & (occ > 0)] >= cut).sum()),
                "difference_from_canonical": {
                    "ink": call_interval(
                        x[pairs[:, 0]] >= cut, raw[pairs[:, 0], 0] >= ref_cut, regions
                    ),
                    "bare": call_interval(
                        x[pairs[:, 1]] >= cut, raw[pairs[:, 1], 0] >= ref_cut, regions
                    ),
                    "near_empty": call_interval(
                        z[near] >= cut, gap[near, 0] >= ref_cut, gap_regions[near]
                    ),
                },
            }
        output["methods"][method] = result
    return output


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    key = json.loads((OUT / "holdout.json").read_text())
    gap_file = OUT / "holdout_gap_sites.json"
    if not gap_file.exists():
        gap_file.write_text(json.dumps(gaps(key), indent=2) + "\n")
    controls = json.loads(gap_file.read_text())
    print("holdout gap controls", len(controls), flush=True)
    centers = [
        (r["site_id"], r["xyz_coarse"], np.array(r["tangent_frame_dyx"]) / 2.4)
        for r in controls
    ]
    extract({"holdout_gap": centers}, fetch=True)
    score(("holdout_gap",), "holdout_gap_")
    results = {size: test(size, key, controls) for size in ("medium", "large")}
    (OUT / "gate.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    for size, row in results.items():
        print(size, row["pairs"], row["regions"], row["near_empty"], row["empty"])
        for name, metrics in row["methods"].items():
            print(name, round(metrics["ranking"]["mean"], 3), metrics["half_recall"])
