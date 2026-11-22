"""Summarize empirical CT scaling, frozen ink transfer and empty-field score behavior."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plane_depth_probe import OBJECTS
from plane_depth_report import grouped_draws
from plane_joint_report import tile_layout
from plane_scale_train import OUT, SIZES, write_json


def load(name):
    return json.loads((OUT / name).read_text())


def differences(runs, selected):
    rng = np.random.default_rng(15143)
    names = list(runs)
    by_metric = {}
    for metric, objects in [
        ("material", OBJECTS),
        ("histogram", OBJECTS),
        ("hard", ["Paris4"]),
    ]:
        means, draws = [], []
        for obj in objects:
            records = [runs[n]["specimens"][obj][metric]["tiles"] for n in names]
            keys = sorted(records[0])
            assert all(sorted(r) == keys for r in records)
            values = np.array([[r[k] for r in records] for k in keys])
            m, d = grouped_draws(tile_layout(keys), values, rng)
            means.append(m)
            draws.append(d)
        by_metric[metric] = np.mean(means, axis=0), np.mean(draws, axis=0)
    regions = sorted(runs[names[0]]["registered"]["by_region"])
    values = np.array(
        [[runs[n]["registered"]["by_region"][r] for n in names] for r in regions]
    )
    indices = rng.integers(len(regions), size=(10000, len(regions)))
    by_metric["registered"] = values.mean(0), values[indices].mean(1)
    comparisons = {}
    references = {
        name: (
            "old_small",
            "small",
            "three_means",
            name + "_matched_tokens",
            name + "_random",
        )
        for name in ("medium", selected)
    }
    for size in ("medium", "large"):
        if size + "_long" in runs:
            references[size + "_long"] = (size, "old_small", "three_means")
    for name, refs in references.items():
        for ref in refs:
            if name == ref:
                continue
            i, j = names.index(name), names.index(ref)
            comparisons[f"{name}_minus_{ref}"] = {
                k: {
                    "difference": float(m[i] - m[j]),
                    "ci95": np.quantile(d[:, i] - d[:, j], [0.025, 0.975]).tolist(),
                }
                for k, (m, d) in by_metric.items()
            }
    return comparisons


def curve_plot(curve, selection, final, extended):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.7), layout="constrained")
    colors = ("#486477", "#286c4e", "#a34d2c")
    for (name, _), color in zip(SIZES.items(), colors, strict=True):
        history = (
            extended["history"]
            if extended and name in ("medium", "large")
            else curve["history"]
        )
        tokens = np.array([r["tokens"] for r in history]) / 1e6
        data = np.array([r["validation"][name] for r in history])
        for ax, val in zip(axes[:2], data.T, strict=True):
            ax.plot(tokens, val, color=color, label=name, lw=1.3)
            ax.set_yscale("log")
            ax.set_xlabel("Million patch-token presentations")
        dev = selection["donor_scores"]
        x = [14400 * 32 * 36 / 1e6, final * 32 * 36 / 1e6]
        y = [dev[f"{name}_{b}"]["macro_ap"] for b in (14400, final)]
        if extended and name in ("medium", "large"):
            end = history[-1]["step"]
            x.append(history[-1]["tokens"] / 1e6)
            y.append(load(f"extended/donor_{name}_{end}.json")["macro_ap"])
        axes[2].plot(x, y, marker="o", color=color, label=name)
    axes[0].set_title("Curvature on held-out chunks")
    axes[1].set_title("Relief on held-out chunks")
    axes[2].set_title("Held-out donor ink AP")
    axes[2].set_xlabel("Million patch-token presentations")
    axes[0].set_ylabel("Smooth L1 loss")
    axes[2].set_ylabel("Macro average precision")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
    axes[0].legend()
    fig.savefig(OUT / "scaling_curve.png", dpi=180)
    plt.close(fig)


def main():
    config = load("config.json")
    final = config["steps"]
    curve, coverage, selection = (
        load(n) for n in ("curve.json", "coverage.json", "selection.json")
    )
    selected = selection["size"]
    names = list(
        dict.fromkeys(
            [
                "old_small",
                *SIZES,
                "three_means",
                "medium_matched_tokens",
                selected + "_matched_tokens",
                "medium_random",
                selected + "_random",
            ]
        )
    )
    runs = {n: load(f"transfer_{n}.json") for n in names}
    extended = None
    if (OUT / "extended/transfer_large.json").exists():
        extended = load("extended/curve.json")
        for k in ("medium", "large"):
            runs[k + "_long"] = load(f"extended/transfer_{k}.json")
    diff = differences(runs, selected)
    write_json(OUT / "paired_differences.json", diff)
    assert curve["history"][-1]["step"] == final
    curve_plot(curve, selection, final, extended)
    lines = [
        "# Scaling fixed-depth CT pretraining",
        "",
        (
            f"Three transformers finished {final:,} updates each on identical examples. Each saw "
            f"{final * config['batch']:,} three-plane fields, or {final * config['batch'] * 36:,} transformer "
            f"token presentations. The fresh training bank covered {coverage['train']['source_voxels']:,} staged "
            f"native voxels and {coverage['train']['distinct_centers']:,} distinct candidate centers across "
            f"{coverage['train']['chunks']:,} source chunks from 35 acquisitions. Rotations and repeated draws "
            "reuse tissue. Another 560 source chunks supplied validation. The old run used 700 training chunks "
            "and 16.59M presentations. [Sampling audit](coverage.json) · [Protocol](protocol.md)"
        ),
        "",
        (
            f"Leaving each ink donor out in turn selected the **{selected}** encoder. Ink readouts were refit "
            "on all three donors for the transfer results. Paris supplied unlabeled CT during pretraining. "
            "All three encoders used seed 31. [Donor-only selection](selection.json)"
        ),
        "",
        "## Pretraining and donor validation",
        "",
        (
            "Losses are the mean of the last four validation checks. The timed comparison charges each arm for "
            "input generation and optimizer work on the same DGX. Its duration is hardware-specific. "
            "Donor AP gives each held-out donor equal weight."
        ),
        "",
        "| Size | Active parameters | Curvature | Relief | Timed updates / seconds | Timed donor AP | Donor AP at 16.59M tokens | Donor AP at full budget |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in SIZES:
        losses = np.mean([r["validation"][name] for r in curve["history"][-4:]], 0)
        t = curve["timed_steps"][name]
        ap = [
            selection["donor_scores"][f"{name}_{b}"]["macro_ap"]
            for b in ("timed", 14400, final)
        ]
        lines.append(
            f"| {name} | {config['trained_parameters'][name]:,} | {losses[0]:.4f} | {losses[1]:.4f} "
            f"| {t['step']:,} / {t['seconds']:.1f} | {ap[0]:.3f} | {ap[1]:.3f} | {ap[2]:.3f} |"
        )
    lines += [
        "",
        "[Curves](scaling_curve.png) · [Validation history](curve.json)",
        "",
        "## Transfer to labeled regions",
        "",
        (
            "The 39-pair registered Paris result averages each region equally and both acquisitions. The older 861-pair "
            "Paris benchmark averages tiles within segments and segments equally. The three-specimen matched result "
            "uses the established pair-difference readout fitted only to donor pairs. The registered and historical "
            "Paris results use the sitewise donor logistic head. The 3-means control takes the mean of a central "
            "3 × 3 window in each of the three normalized planes. All percentages below are pair wins."
        ),
        "",
        "| Model | Registered Paris | Historical Paris | Material-matched, three specimens |",
        "|---|---:|---:|---:|",
    ]
    for n, r in runs.items():
        lines.append(
            f"| {n.replace('_', ' ')} | {r['registered']['mean']:.1%} | "
            f"{r['specimens']['Paris4']['hard']['mean']:.1%} | {r['material_macro']:.1%} |"
        )
    lines += [
        "",
        (
            "Differences use paired regional resampling for the registered test, and paired "
            "segment and tile resampling for the other benchmarks. They are conditional on these scrolls and seed. "
            "[Paired differences and 95% intervals](paired_differences.json)"
        ),
        "",
        "## Absolute ink calls",
        "",
        (
            "Each count uses the archived 0.5 logistic-score cutoff. Measured gaps and near-empty fields "
            "use the same coordinates and intensity occupancy rules as the earlier specificity audit. "
            "Near-empty means >0% to 5% above the material cutoff throughout a 192 × 192 × 38.4 µm slab. "
            "Positive calls on archived surface marks provide a sensitivity comparison. "
            "[Earlier specificity audit](../paris_empty/report.md)"
        ),
        "",
        "| Model | Raw tangent, empty | Raw tangent, near-empty | Surface stack off mesh, near-empty | Marked positives, coarse / fine scan |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, r in runs.items():
        raw = r["gaps"]["raw_tangent_off_mesh"]
        gap = [raw["empty"], raw["near_empty"], r["gaps"]["off_mesh"]["near_empty"]]
        pos = r["registered"]["archived_positive"]
        lines.append(
            f"| {n.replace('_', ' ')} | "
            + " | ".join(f"{g['calls']}/{g['n']}" for g in gap)
            + f" | {pos['calls'][0]}/{pos['n_each_scan']} and {pos['calls'][1]}/{pos['n_each_scan']} |"
        )
    lines += [
        "",
        "## Artifacts",
        "",
        (
            "The size labels map to 64-wide/3-block, 128-wide/6-block, and 256-wide/7-block architectures. "
            "The 144-feature readouts and the pretrained weights are separate files. The raw model produces "
            "curvature and relief predictions until an ink readout is applied. The training archive supports resumption."
        ),
        "",
        (
            f"[Primary encoder](medium_{final}.pt) · [Primary ink readout](readout_medium.npz) · "
            f"[Selected encoder]({selected}_{final}.pt) · [Selected ink readout](readout_{selected}.npz) · "
            "[Training configuration](config.json) · [Sampling and training code](../../../code/foundation/plane_scale_train.py) · "
            "[Evaluation code](../../../code/foundation/plane_scale_probe.py)"
        ),
    ]
    lines += [
        "",
        "To reproduce from the repository root, use the existing project environment.",
        "",
        "```sh",
        ".venv/bin/python code/foundation/plane_scale_corpus.py",
        ".venv/bin/python code/foundation/plane_scale_train.py",
        ".venv/bin/python code/foundation/plane_scale_probe.py --prepare-gaps",
        ".venv/bin/python code/foundation/plane_scale_probe.py",
        ".venv/bin/python code/foundation/plane_scale_report.py",
        "```",
        "",
        (
            "For primary-model inference, start Python with `PYTHONPATH=code/foundation`. "
            "Supply `raw` as an array of shape (N, 3, 24, 24) containing CT intensities on "
            "the physical grid described in the protocol."
        ),
        "",
        "```python",
        "import numpy as np",
        "from scipy.special import expit",
        "from paris_visible_compare import fixed3_input",
        "from plane_depth_probe import features",
        "from plane_scale_probe import load_net",
        "from plane_scale_train import OUT",
        "",
        f"net = load_net('medium', OUT / 'medium_{final}.pt', 'cpu')",
        "values = features(net, fixed3_input(raw), 'legacy_joint', 'cpu', 96)",
        "with np.load(OUT / 'readout_medium.npz') as head:",
        "    ink_score = expit(values @ head['site_weights'] + head['site_bias'])",
        "```",
    ]
    primary = runs["medium"]
    old = runs["old_small"]

    def contrast_text(metric):
        estimate = diff["medium_minus_old_small"][metric]
        low, high = estimate["ci95"]
        return f"{100 * estimate['difference']:+.1f} points [95% interval {100 * low:+.1f}, {100 * high:+.1f}]"

    lines[2:2] = [
        (
            f"At 44.24M presentations, the primary 1M model ranked {primary['registered']['mean']:.1%} of "
            f"registered Paris pairs correctly, compared with {old['registered']['mean']:.1%} for the archived seed-31 "
            f"encoder ({contrast_text('registered')}). On the three material-matched specimens the corresponding "
            f"difference was {contrast_text('material')}. These readouts used ink supervision from other scrolls."
        ),
        "",
    ]
    if (OUT / "reference_loss.json").exists():
        raw = load("reference_loss.json")["old_seed31"]
        i = lines.index("## Transfer to labeled regions")
        lines[i:i] = [
            (
                f"On the exact same fresh validation views, the archived seed-31 model gave curvature "
                f"loss {raw[0]:.4f} and relief loss {raw[1]:.4f}. [Reference check](reference_loss.json)"
            ),
            "",
        ]
    if (OUT / "random_repeats.json").exists():
        repeats = load("random_repeats.json")
        wins = np.array([v["registered"]["mean"] for v in repeats.values()])
        historical = np.array([v["historical"] for v in repeats.values()])
        i = lines.index("## Absolute ink calls")
        lines[i:i] = [
            "## Sensitivity to random initialization",
            "",
            (
                f"The seed-31 untrained 1M encoder scored {wins[list(repeats).index('31')]:.1%} on the 39 registered pairs. "
                f"An exploratory repeat across seven untrained initializations gave a median of {np.median(wins):.1%} "
                f"and a range of {wins.min():.1%}–{wins.max():.1%}. Across the 861 older Paris pairs the untrained "
                f"median was {np.median(historical):.1%} (range {historical.min():.1%}–{historical.max():.1%}). "
                "Every random encoder received the same donor-trained linear classifier fitting procedure as the "
                "trained encoder. These repeats measure initial-feature variability on fixed sites. "
                "[Results by seed](random_repeats.json)"
            ),
            "",
        ]
        i = lines.index(".venv/bin/python code/foundation/plane_scale_report.py")
        lines[i:i] = [
            ".venv/bin/python code/foundation/plane_scale_probe.py --random-controls"
        ]
    if extended:
        end = extended["history"][-1]["step"]
        big = runs["large_long"]
        lines[2:2] = [
            (
                f"The two larger encoders reached **{end:,} updates**. The 4.36M encoder had the lowest held-out "
                f"CT losses. Its frozen ink readout ranked {big['registered']['mean']:.1%} of 39 registered Paris "
                f"pairs correctly, {big['specimens']['Paris4']['hard']['mean']:.1%} of the 861 historical Paris "
                f"pairs, and {big['material_macro']:.1%} on the three-specimen material-matched benchmark. "
                "Ink gains varied across tests."
            ),
            "",
        ]
        length = [
            "## Longer pretraining",
            "",
            (
                f"The 1M and 4.36M encoders continued from their optimizer checkpoints to {end:,} updates on the same "
                f"sampling stream, for {end * 32:,} fields and {end * 32 * 36:,} spatial token presentations each. "
                "This gives the larger model about 20 presentations per trained parameter. The original donor-only "
                "architecture selection at 38,400 updates was kept fixed."
            ),
            "",
            "| Size | Curvature | Relief | Held-out donor AP | Registered Paris | Historical Paris | Three-specimen material match |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k in ("medium", "large"):
            losses = np.mean(
                [r["validation"][k] for r in extended["history"][-4:]], axis=0
            )
            r = runs[k + "_long"]
            donor = load(f"extended/donor_{k}_{end}.json")["macro_ap"]
            length.append(
                f"| {k} | {losses[0]:.4f} | {losses[1]:.4f} | {donor:.3f} | "
                f"{r['registered']['mean']:.1%} | {r['specimens']['Paris4']['hard']['mean']:.1%} | "
                f"{r['material_macro']:.1%} |"
            )
        length.extend(
            [
                "",
                (
                    f"[1M weights](extended/medium_{end}.pt) · [1M readout](extended/readout_medium.npz) · "
                    f"[4.36M weights](extended/large_{end}.pt) · [4.36M readout](extended/readout_large.npz)"
                ),
                "",
            ]
        )
        i = lines.index("## Absolute ink calls")
        lines[i:i] = length
        i = lines.index(".venv/bin/python code/foundation/plane_scale_report.py")
        lines[i:i] = [
            ".venv/bin/python code/foundation/plane_scale_train.py --sizes medium large --steps 76800 --extend-from outputs/foundation/plane_scale/resume.pt --out outputs/foundation/plane_scale/extended",
            ".venv/bin/python code/foundation/plane_scale_probe.py --length-study --out outputs/foundation/plane_scale/extended",
        ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
