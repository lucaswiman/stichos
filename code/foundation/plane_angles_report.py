"""Compare ranking at identical points and calls at the unchanged donor decision threshold."""

import json

import matplotlib.pyplot as plt
import numpy as np
from paris_visible_align import DATA, OUTPUT
from paris_visible_compare import match_pairs
from plane_angles import ARMS, CACHE, GAPS, MODELS, OUT, VIEWS
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def pair_results(values, baseline, pairs, groups):
    def by_region(logits):
        d = logits[:, pairs[:, 0]] - logits[:, pairs[:, 1]]
        wins = (d > 0).astype(float) + 0.5 * (d == 0)
        return np.stack([wins[:, groups == g].mean(1) for g in np.unique(groups)])

    wins, ref = by_region(values), by_region(baseline)
    delta = (wins - ref).mean(1)
    resample = np.random.default_rng(66099).integers(
        len(delta), size=(20000, len(delta))
    )
    return {
        "pairs": len(pairs),
        "regions": len(delta),
        "mean": wins.mean(),
        "per_scan": wins.mean(0).tolist(),
        "delta": delta.mean(),
        "delta_interval": np.quantile(delta[resample].mean(1), [0.025, 0.975]).tolist(),
        "region_wins": dict(zip(np.unique(groups), wins.mean(1).tolist(), strict=True)),
    }


def region_data(group, scores, key):
    scans = ["coarse", "fine"] if group == "registered" else ["new_regions"]
    ids = scores[scans[0] + "_ids"]
    for name in scans:
        np.testing.assert_array_equal(scores[name + "_ids"], ids)
    raw = np.stack([scores[name] for name in scans])
    valid = np.isfinite(raw).all((0, 2))
    pairs, groups, excluded = match_pairs(key, ids.tolist(), valid)
    return raw, ids, valid, pairs, groups, excluded


def methods():
    yield "canonical", np.array([0]), "mean"
    for i, arm in enumerate(ARMS):
        idx = 1 + i * VIEWS + np.arange(VIEWS)
        for n in (1, 4, VIEWS):
            yield f"{arm}_mean{n}", idx[:n], "mean"
        yield f"{arm}_median{VIEWS}", idx, "median"


def align(reference, ids, values):
    idx = {v: i for i, v in enumerate(reference)}
    return values[..., [idx[k] for k in ids]]


def summary(size):
    scores = np.load(OUT / f"{size}.npz")
    confirm = np.load(OUT / f"new_regions_{size}.npz")
    raw_key = json.loads((DATA / "published_sites.json").read_text())
    new_key = json.loads((OUT / "new_regions.json").read_text())
    r, ids, valid, pairs, regions, exc = region_data("registered", scores, raw_key)
    fresh, _, _, newpairs, newregions, newexc = region_data("new", confirm, new_key)
    labels = {row["site_id"]: row["label"] for row in raw_key}
    y = np.array([labels[k] for k in ids])
    bare = np.isin(
        ids,
        json.loads((OUTPUT / "reader_agreement.json").read_text())[
            "all_four_agreed_bare"
        ],
    )
    gap = scores["gap"]
    gv = np.isfinite(gap).all(1)
    gap_ids = scores["gap_ids"]
    with np.load(GAPS) as archive, np.load(MODELS / f"scores_{size}.npz") as ref:
        loc = archive["raw_tangent_off_mesh_loc"]
        occ = align(loc, gap_ids, archive["raw_tangent_off_mesh_stats"][:, 1])
        origin = align(ref["registered_sites"], ids, ref["registered_logits"])
        maxerr = np.max(abs(r[..., 0] - origin))
        gaperr = np.max(
            abs(gap[:, 0] - align(loc, gap_ids, ref["raw_tangent_off_mesh"]))
        )
        if max(maxerr, gaperr) > 0.002:
            raise ValueError("Native sampler failed canonical logit reproduction")
    near, empty = gv & (occ > 0), gv & (occ == 0)
    positive, negative = valid & (y == 1), valid & (y == 0)
    output = {
        "canonical_max_logit_error": float(max(maxerr, gaperr)),
        "excluded_registered_pairs": exc,
        "excluded_new_pairs": newexc,
        "counts": {
            k: int(v.sum())
            for k, v in (
                ("positive", positive),
                ("negative", negative),
                ("visually_bare", valid & bare),
                ("empty", empty),
                ("near_empty", near),
            )
        },
        "methods": {},
    }
    for name, idx, agg in methods():
        pool = np.mean if agg == "mean" else np.median
        value, new, g = [pool(x[..., idx], axis=-1) for x in (r, fresh, gap)]
        # Diagnostic recalibration uses only the 24 new regions. Retain half their marked positives.
        threshold = float(np.median(new[:, newpairs[:, 0]]))
        record = {
            "registered": pair_results(value, r[..., 0], pairs, regions),
            "new": pair_results(new, fresh[..., 0], newpairs, newregions),
            "registered_positive_calls": (value[:, positive] >= 0).sum(1).tolist(),
            "registered_negative_calls": (value[:, negative] >= 0).sum(1).tolist(),
            "visually_bare_calls": (value[:, valid & bare] >= 0).sum(1).tolist(),
            "new_positive_calls": int((new[:, newpairs[:, 0]] >= 0).sum()),
            "new_negative_calls": int((new[:, newpairs[:, 1]] >= 0).sum()),
            "empty_calls": int((g[empty] >= 0).sum()),
            "near_empty_calls": int((g[near] >= 0).sum()),
            "scan_correlation": spearmanr(value[0, valid], value[1, valid]).statistic,
            "positive_vs_near_empty_auc": roc_auc_score(
                np.r_[np.ones(positive.sum()), np.zeros(near.sum())],
                np.r_[value[0, positive], g[near]],
            ),
            "bare_vs_near_empty_auc": roc_auc_score(
                np.r_[np.ones(negative.sum()), np.zeros(near.sum())],
                np.r_[value[0, negative], g[near]],
            ),
            "half_sensitivity_calibration": {
                "threshold": threshold,
                "new_positive_calls": int((new[:, newpairs[:, 0]] >= threshold).sum()),
                "new_bare_calls": int((new[:, newpairs[:, 1]] >= threshold).sum()),
                "registered_positive_calls": (value[:, positive] >= threshold)
                .sum(1)
                .tolist(),
                "registered_negative_calls": (value[:, negative] >= threshold)
                .sum(1)
                .tolist(),
                "empty_calls": int((g[empty] >= threshold).sum()),
                "near_empty_calls": int((g[near] >= threshold).sum()),
            },
        }
        output["methods"][name] = record
    return output


def tissue():
    archive = np.load(CACHE / "gap.npz")
    cut = json.loads(GAPS.with_name("results.json").read_text())["calibration"][
        "coarse"
    ]["threshold"]
    occupied = (archive["images"] > cut).mean((2, 3, 4))
    return {
        name: float((occupied[:, idx] > 0.05).mean())
        for name, idx, agg in methods()
        if (len(idx) == VIEWS and agg == "mean") or name == "canonical"
    }


def figure(result):
    names = ["tangent", "cone15", "cone45", "edge_on", "isotropic"]
    labels = ["Tangent", "Up to 15°", "Up to 45°", "Edge-on", "Unrestricted"]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9.2, 4.0))
    for ax, size, title in zip(
        axes, ("medium", "large"), ("1.01M parameters", "4.36M parameters"), strict=True
    ):
        for i, (group, legend, color) in enumerate(
            (
                ("registered", "39 pairs in 7 regions", "#a64a23"),
                ("new", "96 pairs in 24 new regions", "#176175"),
            )
        ):
            rows = [result[size]["methods"][arm + "_mean12"][group] for arm in names]
            delta = np.array([r["delta"] for r in rows])
            lo, hi = np.array([r["delta_interval"] for r in rows]).T
            ax.errorbar(
                100 * delta,
                np.arange(len(rows)) + (i - 0.5) * 0.3,
                xerr=100 * np.stack([delta - lo, hi - delta]),
                color=color,
                fmt="o",
                capsize=2,
                lw=1.5,
                ms=4,
                label=legend,
            )
        ax.axvline(0, color="#636668", lw=0.9, ls="--")
        ax.set_title(title)
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.28, top=0.90, wspace=0.10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.55, -0.01),
        ncols=2,
        frameon=False,
    )
    fig.supxlabel("Change in ink-over-bare pair wins (percentage points)", y=0.106)
    fig.savefig(OUT / "ranking.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    result = {size: summary(size) for size in ("medium", "large")}
    result["gap_views_above_5pct_tissue"] = tissue()
    figure(result)
    (OUT / "comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for size in ("medium", "large"):
        print(
            size,
            result[size]["counts"],
            "max error",
            result[size]["canonical_max_logit_error"],
        )
        for name, row in result[size]["methods"].items():
            if name.endswith("mean12") or name == "canonical":
                print(
                    name,
                    *[round(row[k]["mean"] * 100, 1) for k in ("registered", "new")],
                    np.round(np.array(row["new"]["delta_interval"]) * 100, 1),
                    row["registered_positive_calls"],
                    row["new_positive_calls"],
                    row["new_negative_calls"],
                    row["empty_calls"],
                    row["near_empty_calls"],
                    round(row["scan_correlation"], 2),
                )
