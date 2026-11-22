"""Regrade the previous calls and evaluate new random views against their own footprint."""

import csv
import json

import numpy as np
from paris_visible_compare import match_pairs
from plane_angles import OUT as PREVIOUS
from plane_angles import orientations
from plane_footprint import OUT, POLICIES, SEEDS, TRAIN, VIEWS, key, sites
from sklearn.metrics import roc_auc_score


def counts(bits):
    return {
        "ink": int(((bits & 1) > 0).sum()),
        "bare_only": int((bits == 2).sum()),
        "unknown_mark": int(((bits & 1 == 0) & (bits & 4 > 0)).sum()),
        "no_sheet": int((bits == 0).sum()),
    }


def auc(bits, scores):
    keep = ((bits & 1) > 0) | (bits == 2)
    y = (bits[keep] & 1) > 0
    return float(roc_auc_score(y, scores[keep])) if len(np.unique(y)) == 2 else None


def region_interval(values, groups):
    if not len(values):
        return None
    groups = np.array(groups)
    vals = np.array(values)
    by_region = np.array([vals[groups == g].mean() for g in np.unique(groups)])
    rng = np.random.default_rng(45372)
    boot = by_region[rng.integers(len(by_region), size=(10000, len(by_region)))].mean(1)
    return {
        "mean": float(by_region.mean()),
        "interval": np.quantile(boot, [0.025, 0.975]).tolist(),
        "sites": len(vals),
        "regions": len(by_region),
    }


def within_view(bits, scores, angles, regions, tilt_limit=180):
    values, groups = [], []
    for b, s, a, g in zip(bits, scores, angles, regions, strict=True):
        p, n = np.flatnonzero(b & 1), np.flatnonzero(b == 2)
        keep = np.abs(a[p, None] - a[n]) <= tilt_limit
        if keep.any():
            d = (s[p, None] - s[n])[keep]
            values.append(np.mean((d > 0) + 0.5 * (d == 0)))
            groups.append(g)
    return region_interval(values, groups)


def confusion(bits, scores, cutoff):
    call = scores >= cutoff
    return {
        "cutoff": float(cutoff),
        "truth": counts(bits),
        "called": counts(bits[call]),
        "auc": auc(bits, scores),
    }


def fixed_audit(rows, masks, central, random_logits):
    result = {}
    gate = json.loads((PREVIOUS / "gate.json").read_text())
    std = np.r_[0, np.arange(25, 37)]
    for size in ("medium", "large"):
        result[size] = {}
        for group in ("holdout_gap", "old_gap"):
            select = np.array(
                [r["group"] == group and r.get("occupancy", 0) > 0 for r in rows]
            )
            indices = np.flatnonzero(select)
            b = masks[select]
            if group == "holdout_gap":
                raw = np.load(PREVIOUS / f"holdout_gap_{size}.npz")
                ids = raw["holdout_gap_ids"].tolist()
                z = raw["holdout_gap"][[ids.index(rows[i]["site_id"]) for i in indices]]
                rec = gate[size]
                methods = rec["methods"]
                canon = z[:, 0] >= methods["canonical"]["half_recall"]["threshold"]
                passed = (z[:, 25:37].mean(1) >= rec["veto_logit"]) & (
                    z[:, 0]
                    >= methods["veto_then_canonical"]["half_recall"]["threshold"]
                )
                assert canon.sum() == methods["canonical"]["half_recall"]["near_empty"]
                assert (
                    passed.sum()
                    == methods["veto_then_canonical"]["half_recall"]["near_empty"]
                )
                cases = {
                    "all": np.ones(len(b), bool),
                    "canonical_called": canon,
                    "veto_called": passed,
                    "removed": canon & ~passed,
                    "added": passed & ~canon,
                }
            else:
                raw = np.load(PREVIOUS / f"{size}.npz")
                ids = raw["gap_ids"].tolist()
                z = raw["gap"][[ids.index(rows[i]["site_id"]) for i in indices]]
                cases = {
                    "all": np.ones(len(b), bool),
                    "original_donor_cutoff": z[:, 0] >= 0,
                    "converged_donor_cutoff": random_logits[size][select, 0] >= 0,
                }
            out = {}
            for name, s in cases.items():
                out[name] = {
                    "n": int(s.sum()),
                    "center_voxel": counts(central[select][s]),
                }
                for channel, kind in enumerate(
                    ("exact_planes", "planes_2p4um", "planes_9p6um", "filled_slab")
                ):
                    out[name][kind] = {
                        "canonical": counts(b[s, 0, channel]),
                        "canonical_and_obliques": counts(
                            np.bitwise_or.reduce(b[s][:, std, channel], axis=1)
                        ),
                    }
            result[size][group] = out
    return result


def evaluate(rows, z, frames, bits):
    hold, cal, gaps = [
        np.array([r["group"] == group for r in rows])
        for group in ("holdout", "new_regions", "holdout_gap")
    ]
    near = gaps & np.array([r.get("occupancy", 0) > 0 for r in rows])
    records = [r for r in rows if r["group"] == "holdout"]
    pairs, regions, _ = match_pairs(
        records, [r["site_id"] for r in records], np.ones(hold.sum(), bool)
    )
    cal_rows = [r for r in rows if r["group"] == "new_regions"]
    cp, cr, _ = match_pairs(
        cal_rows, [r["site_id"] for r in cal_rows], np.ones(cal.sum(), bool)
    )

    def calibration_wins(value):
        diff = value[cal][cp[:, 0]] - value[cal][cp[:, 1]]
        return (diff > 0) + 0.5 * (diff == 0)

    gap_regions = np.array([r["region"] for r in rows if r["group"] == "holdout_gap"])

    def pair_wins(value):
        d = value[hold][pairs[:, 0]] - value[hold][pairs[:, 1]]
        return (d > 0) + 0.5 * (d == 0)

    def wins(value):
        return region_interval(pair_wins(value), regions)

    result = {
        "center_canonical": wins(z[:, 0]),
        "calibration_center_canonical": region_interval(calibration_wins(z[:, 0]), cr),
    }
    for k, policy in enumerate(POLICIES):
        ix = 1 + k * len(SEEDS) * VIEWS + np.arange(len(SEEDS) * VIEWS)
        angles = np.degrees(np.arccos(abs(frames[:, ix, 0, 0]).clip(0, 1)))
        truth, view = bits[:, ix], z[:, ix]
        cal_cut = np.median(view[cal][truth[cal] & 1 > 0])
        record = {
            "angles_deg_quantiles": np.quantile(
                angles, [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "center_mean36": wins(view.mean(1)),
            "calibration_center_mean36": region_interval(
                calibration_wins(view.mean(1)), cr
            ),
            "calibration_center_change": region_interval(
                calibration_wins(view.mean(1)) - calibration_wins(z[:, 0]), cr
            ),
            "center_mean36_minus_canonical": region_interval(
                pair_wins(view.mean(1)) - pair_wins(z[:, 0]), regions
            ),
            "center_prefix_by_seed": {
                n: [
                    wins(view[:, j * VIEWS : j * VIEWS + n].mean(1))["mean"]
                    for j in range(len(SEEDS))
                ]
                for n in (1, 4, 8, 12)
            },
            "per_view_all_gaps": confusion(truth[gaps], view[gaps], cal_cut),
            "per_view_near_empty": confusion(truth[near], view[near], cal_cut),
            "same_site": within_view(
                truth[gaps], view[gaps], angles[gaps], gap_regions
            ),
            "same_site_within_10deg": within_view(
                truth[gaps], view[gaps], angles[gaps], gap_regions, 10
            ),
            "draws": [],
        }
        for j, seed in enumerate(SEEDS):
            sl = slice(VIEWS * j, VIEWS * (j + 1))
            v, b = view[:, sl], truth[:, sl]
            union = np.bitwise_or.reduce(b, axis=1)
            row = {"seed": seed}
            for agg_name, score in (("mean", v.mean(1)), ("max", v.max(1))):
                cut = np.median(score[cal & (union & 1 > 0)])
                row[agg_name] = {
                    "center_ranking": wins(score),
                    "all_gaps": confusion(union[gaps], score[gaps], cut),
                    "near_empty": confusion(union[near], score[near], cut),
                }
                high = score >= cut
                localized = ((v >= cut) & (b & 1 > 0)).any(1)
                row[agg_name]["near_empty_calls_with_positive_view_above_cutoff"] = int(
                    (near & high & localized).sum()
                )
            record["draws"].append(row)
        result[policy] = record
    return result


def main():
    rows = sites()
    atlas = np.load(OUT / "footprints.npz")
    raw = np.load(OUT / "random_views.npz")
    np.testing.assert_array_equal(atlas["ids"], raw["ids"])
    np.testing.assert_array_equal(raw["ids"], [key(r) for r in rows])
    new = np.r_[0, np.arange(len(orientations()), atlas["frames"].shape[1])]
    np.testing.assert_allclose(raw["frames"], atlas["frames"][:, new])
    assert raw["valid"].all()
    masks = np.bitwise_or.reduce(atlas["masks"], axis=0)
    central = np.bitwise_or.reduce(atlas["center"], axis=0)
    scores = {s: raw[s] for s in ("medium", "large")}
    result = {"previous": fixed_audit(rows, masks, central, scores), "random": {}}
    for size, z in scores.items():
        # Check registered empty-benchmark IDs, not just equal length, for the converged checkpoint.
        with (
            np.load(PREVIOUS / f"{size}.npz") as old,
            np.load(TRAIN / f"scores_{size}_plateau.npz") as archived,
        ):
            from plane_angles import GAPS

            with np.load(GAPS) as controls:
                lookup = dict(
                    zip(
                        controls["raw_tangent_off_mesh_loc"],
                        archived["raw_tangent_off_mesh"],
                        strict=True,
                    )
                )
            subset = np.array([r["group"] == "old_gap" for r in rows])
            np.testing.assert_array_equal(
                [r["site_id"] for r in rows if r["group"] == "old_gap"], old["gap_ids"]
            )
            np.testing.assert_allclose(
                z[subset, 0],
                [lookup[r["site_id"]] for r in rows if r["group"] == "old_gap"],
                atol=0.003,
            )
        result["random"][size] = {
            label: evaluate(rows, z, raw["frames"], masks[:, new, channel])
            for channel, label in enumerate(
                ("exact_planes", "planes_2p4um", "planes_9p6um", "filled_slab")
            )
        }
    (OUT / "comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (OUT / "sites.csv").open("w") as h:
        writer = csv.writer(h)
        writer.writerow(
            [
                "site",
                "occupancy",
                "center_mask",
                "canonical_plane_mask",
                "canonical_slab_mask",
                "old_gate_union_mask",
                "new_shallow_seed1_union_mask",
                "new_unrestricted_seed1_union_mask",
            ]
        )
        for i, r in enumerate(rows):
            bits = masks[i, :, 0]
            unions = [
                int(np.bitwise_or.reduce(bits[ix]))
                for ix in (np.r_[0, 25:37], new[1:13], new[37:49])
            ]
            writer.writerow(
                [
                    key(r),
                    r.get("occupancy", ""),
                    central[i],
                    masks[i, 0, 0],
                    masks[i, 0, 3],
                    *unions,
                ]
            )


if __name__ == "__main__":
    main()
