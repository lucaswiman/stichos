"""Aggregate frozen-readout scores across seeds and bootstrap paired spatial differences."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plane_confirm import bootstrap
from plane_joint import ARMS, OUT

SEEDS = (31, 79)
BUDGETS = (9600, 19200)
OBJECTS = ("PHerc0139", "PHerc0009B", "PHerc0500P2")
METHODS = ("random", *ARMS)


def tile_layout(keys):
    return np.array([k.split("_")[1] for k in keys])


def grouped(values, groups):
    return float(np.mean([values[groups == g].mean() for g in np.unique(groups)]))


def macro_comparison(specimens, methods=METHODS):
    """Paired inference conditional on the three fixed physical specimens and two seeds."""
    rng = np.random.default_rng(20568)
    draws = np.zeros((5000, len(methods)))
    scores = []
    for groups, values in specimens:
        segments = np.unique(groups)
        chosen = rng.integers(len(segments), size=(len(draws), len(segments)))
        segment_means = []
        for j, g in enumerate(segments):
            tiles = np.stack([values[arm][groups == g] for arm in methods], axis=1)
            segment_means.append(tiles.mean(0))
            for k in range(len(segments)):
                mask = chosen[:, k] == j
                counts = rng.multinomial(
                    len(tiles), np.full(len(tiles), 1 / len(tiles)), size=mask.sum()
                )
                draws[mask] += (counts @ tiles) / (
                    len(tiles) * len(segments) * len(specimens)
                )
        scores.append(np.mean(segment_means, axis=0))
    points = dict(zip(methods, np.mean(scores, axis=0).tolist(), strict=True))
    contrasts = {}
    for i, arm in enumerate(methods[:-1]):
        contrasts[arm] = {
            "difference": points["joint"] - points[arm],
            "interval": np.quantile(
                draws[:, -1] - draws[:, i], [0.025, 0.975]
            ).tolist(),
        }
    return {"scores": points, "joint_minus": contrasts}


def results():
    by_budget = {}
    for steps in BUDGETS:
        runs = {
            (seed, arm): json.loads(
                (
                    OUT
                    / f"seed_{seed}"
                    / f"ink_{arm}_{0 if arm == 'random' else steps}.json"
                ).read_text()
            )["specimens"]
            for seed in SEEDS
            for arm in METHODS
        }
        rows = {}
        by_specimen = {"material": [], "histogram": []}
        for obj in (*OBJECTS, "Paris4"):
            example = runs[(31, "joint")][obj]
            for name in ("hard",) if obj == "Paris4" else ("material", "histogram"):
                keys = sorted(example[name]["tiles"])
                groups = tile_layout(keys)
                values = {}
                for (seed, arm), run in runs.items():
                    record = run[obj][name]
                    assert (
                        record["pairs"] == example[name]["pairs"]
                        and sorted(record["tiles"]) == keys
                    )
                    values[(seed, arm)] = np.array([record["tiles"][k] for k in keys])
                mean = {a: (values[(31, a)] + values[(79, a)]) * 0.5 for a in METHODS}
                if name in by_specimen:
                    by_specimen[name].append((groups, mean))
                scores = {a: grouped(v, groups) for a, v in mean.items()}
                contrasts = {}
                for comp in ("curvature", "relief", "random"):
                    rec = bootstrap(groups, mean["joint"] - mean[comp])
                    contrasts[comp] = {
                        "difference": rec["mean"],
                        "interval": rec["interval"],
                    }
                rows[obj + "_" + name] = {
                    "pairs": example[name]["pairs"],
                    "tiles": len(keys),
                    "segments": len(set(groups)),
                    "scores": scores,
                    "joint_minus": contrasts,
                    "seed_scores": {
                        str(s): {a: grouped(values[(s, a)], groups) for a in METHODS}
                        for s in SEEDS
                    },
                }
            if obj != "Paris4":
                rows[obj + "_ap"] = {
                    "prevalence": example["positives"] / example["sites"],
                    "sites": example["sites"],
                    "scores": {
                        a: float(np.mean([runs[(s, a)][obj]["ap"] for s in SEEDS]))
                        for a in METHODS
                    },
                }
        rows.update(
            {
                "macro_" + key: macro_comparison(values)
                for key, values in by_specimen.items()
            }
        )
        by_budget[steps] = rows
    return by_budget


def plot(rows):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, key, title in zip(
        axs,
        ("material", "histogram"),
        ("Matched on four CT measurements", "Matched on histogram score"),
    ):
        for i, obj in enumerate(OBJECTS):
            for comparator, y, col in (
                ("curvature", i - 0.12, "#267694"),
                ("relief", i + 0.12, "#b76113"),
            ):
                r = rows[obj + "_" + key]["joint_minus"][comparator]
                lo, hi = np.array(r["interval"]) * 100
                v = 100 * r["difference"]
                ax.errorbar(
                    v,
                    y,
                    xerr=[[v - lo], [hi - v]],
                    fmt="o",
                    capsize=3,
                    color=col,
                    label=f"Joint minus {comparator}" if i == 0 else None,
                )
        ax.axvline(0, color="#777777", ls="--", lw=1)
        ax.set(
            yticks=range(3),
            yticklabels=OBJECTS,
            ylim=(2.5, -0.5),
            xlabel="Difference in percentage points",
            title=title,
        )
        ax.spines[["right", "top"]].set_visible(False)
    low = min(a.get_xlim()[0] for a in axs)
    high = max(a.get_xlim()[1] for a in axs)
    for a in axs:
        a.set_xlim(low, high)
    axs[1].legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=False,
    )
    fig.suptitle("Frozen ink readouts after 9,600 pretraining updates")
    fig.savefig(OUT / "paired_differences.png", dpi=165)
    plt.close(fig)


def describe_delta(record):
    d = record["difference"] * 100
    lo, hi = np.array(record["interval"]) * 100
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main():
    data = results()
    (OUT / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    text = [
        "# Curvature and relief on one raw CT encoder",
        "",
        "At the primary checkpoint, the joint encoder improved on curvature alone on the four-measurement test and on relief alone on the histogram test. The stronger single objective on each test performed about as well as the joint model. More training reduced both held-out CT losses and left the joint ink scores nearly unchanged. The random frozen encoder was competitive on the four-measurement test. Paris 4 local ink ranking remained near chance.",
        "",
        "Two seeds, three pretraining arms and two matched update budgets. Every arm for a seed received identical CT crops and corruptions. One standardized three-plane input and one encoder forward pass feed the active heads on every update. The curvature target uses per-plane intensity ranks. The relief target includes intensity relative to neighboring voxels and depth planes. Losses are scaled by fixed training-only zero-prediction errors. Separate heads make both predictions in the joint arm. [Locked protocol](protocol.md) · [Training](../../../code/foundation/plane_joint.py) · [Frozen readouts](../../../code/foundation/plane_joint_probe.py)",
        "",
        "Ink supervision used PHerc0814, PHerc0841 and PHerc1667. PHerc0139 contributed unlabeled pretraining CT. PHerc0009B and PHerc0500P2 were outside both training stages. On the four-measurement test the readout learned from 10,896 within-tile donor pairs matched on absolute CT intensity, local contrast, groove response and through-plane contrast. Regularization was selected independently for each encoder by leave-one-donor-out validation. The histogram test used sitewise logistic regression on 23,445 donor sites and the established 0.1-logit histogram caliper. All encoders stayed frozen. These are reused benchmarks. [Sampling and eligibility](../plane_ssl/report.md)",
        "",
    ]
    for step in BUDGETS:
        rows = data[step]
        text += [
            f"## {step:,} pretraining updates",
            "",
            "Win rates are percentages. Differences are percentage points with 95% paired spatial bootstrap intervals. Tiles have equal weight within segment and segments have equal weight within specimen. Intervals describe the sampled regions, conditional on the two seeds. Random uses the same frozen architecture and readout fitting.",
            "",
            "| Test | Pairs | Random | Curvature | Relief | Joint | Joint − curvature | Joint − relief |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for kind in ("material", "histogram", "hard"):
            for obj in ("Paris4",) if kind == "hard" else OBJECTS:
                rec = rows[obj + "_" + kind]
                values = " | ".join(f"{100 * rec['scores'][a]:.1f}" for a in METHODS)
                delta = " | ".join(
                    describe_delta(rec["joint_minus"][a])
                    for a in ("curvature", "relief")
                )
                text.append(
                    f"| {obj}, {kind} | {rec['pairs']:,} | {values} | {delta} |"
                )
        for key in ("material", "histogram"):
            rec = rows["macro_" + key]
            values = " | ".join(f"{100 * rec['scores'][a]:.1f}" for a in METHODS)
            delta = " | ".join(
                describe_delta(rec["joint_minus"][a]) for a in ("curvature", "relief")
            )
            text.append(f"| Three-specimen mean, {key} | — | {values} | {delta} |")
        text += [
            "",
            "| Annotated site sample | Sites | Ink fraction | Random AP | Curvature AP | Relief AP | Joint AP |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for obj in OBJECTS:
            rec = rows[obj + "_ap"]
            text.append(
                f"| {obj} | {rec['sites']:,} | {rec['prevalence']:.3f} | "
                + " | ".join(f"{rec['scores'][a]:.3f}" for a in METHODS)
                + " |"
            )
        text += [
            "",
            "AP is average precision over the sampled annotated sites. These samples were enriched for ink and grooved bare papyrus. Whole-scroll deployment precision requires representative sampling.",
            "",
        ]
    text += [
        "## Held-out CT loss",
        "",
        "Raw smooth L1 losses averaged over both seeds and the last four validation checks at each budget. Each head predicts eight fields. CT loss measures recovery of a pretraining target. The comparisons above measure ink transfer.",
        "",
        "| Updates | Curvature alone | Curvature in joint model | Relief alone | Relief in joint model |",
        "|---:|---:|---:|---:|---:|",
    ]
    for step in BUDGETS:
        vals = []
        for arm, index in (("curvature", 0), ("joint", 0), ("relief", 0), ("joint", 1)):
            checks = []
            for seed in SEEDS:
                history = json.loads((OUT / f"seed_{seed}" / "curve.json").read_text())[
                    "history"
                ]
                checks += [
                    r["validation"][arm][index]
                    for r in history
                    if step - 1600 < r["step"] <= step
                ]
            assert len(checks) == 8
            vals.append(np.mean(checks))
        text.append(f"| {step:,} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    text += [
        "",
        "![Paired spatial comparisons at the primary checkpoint](paired_differences.png)",
        "",
        "Each seed used its own GPU. All three arms used the same optimizer, batch size and initialization within a seed. The 35 input files on the two machines matched by SHA-256. Single-objective controls were retrained with the common input pipeline, so historical curvature-only scores with rank-transformed inputs are a different comparison. [Corpus hashes](corpus.sha256) · [Seed 31 curves](seed_31/curve.json) · [Seed 79 curves](seed_79/curve.json) · [Per-seed scores and paired comparisons](results.json)",
    ]
    (OUT / "report.md").write_text("\n".join(text) + "\n")
    plot(data[9600])


if __name__ == "__main__":
    main()
