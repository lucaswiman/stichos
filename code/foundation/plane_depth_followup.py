"""Summarize the pretraining resolution diagnostic and the center-masking follow-up."""

import json

import numpy as np
from plane_depth_report import grouped_draws
from plane_depth_train import ARMS, OUT

BUDGETS = (9600, 19200)
DONOR_FREE = ("PHerc0139", "PHerc0009B", "PHerc0500P2")


def pitch_panel(step):
    reports = [
        json.loads((OUT / f"seed_{seed}/pitch_validation_{step}.json").read_text())
        for seed in (31, 79)
    ]
    rows = []
    lines = []
    for fine in (True, False):
        first, second = (
            [r for r in report["scrolls"] if (r["pitch_um"] < 4) == fine]
            for report in reports
        )
        assert [r["scroll"] for r in first] == [r["scroll"] for r in second]
        values = {
            a: np.mean([r["losses"][a] for r in first + second], axis=0).tolist()
            for a in ARMS
        }
        pitch = "2.4 µm" if fine else "7.91–9.362 µm"
        rows.append({"pitch": pitch, "scrolls": len(first), "values": values})
        cells = [f"{step:,}", pitch, str(len(first))]
        cells.extend(f"{values[a][0]:.4f} / {values[a][1]:.4f}" for a in ARMS)
        lines.append("| " + " | ".join(cells) + " |")
    return rows, lines


def paired(masked, baseline, metric, specimens):
    rng = np.random.default_rng(20568)
    deltas = []
    draws = []
    for specimen in specimens:
        a = masked[specimen][metric]["tiles"]
        b = baseline[specimen][metric]["tiles"]
        keys = sorted(a)
        assert keys == sorted(b)
        groups = np.array([key.split("_")[1] for key in keys])
        values = np.array([[a[k], b[k]] for k in keys])
        means, bootstrap = grouped_draws(groups, values, rng)
        deltas.append(means)
        draws.append(bootstrap[:, 0] - bootstrap[:, 1])
    rates = np.mean(deltas, axis=0)
    interval = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
    return {
        "left": float(rates[0]),
        "right": float(rates[1]),
        "delta": float(rates[0] - rates[1]),
        "interval": interval.tolist(),
    }


def main():
    dest = OUT / "hidden_center"
    lines = [
        "# Depth diagnostics",
        "",
        "## Does physical spacing matter more on the finest raw scans?",
        "",
        (
            "Each cell gives curvature loss / relief loss. Both seeds saw the same separately seeded validation panel, "
            "with 96 random oriented views per scroll. Each scroll has equal weight within its pitch group. The physical "
            "relief target uses the planes at nominal ±19.2 µm in every arm."
        ),
        "",
        "| Updates | Native pitch | Scrolls | Native 3 | Fixed 3 | Token 3 | Token 11 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    output = {"pitch": {}, "hidden_center": {}}
    for step in BUDGETS:
        output["pitch"][step], table = pitch_panel(step)
        lines.extend(table)
    lines.extend(
        [
            "",
            "## Hiding the middle plane during pretraining",
            "",
            (
                "Exploratory seed 79. The model saw the center plane on half the training patches. On the other half it "
                "had to predict its texture using nearby planes alone. Ink scoring used all measured inputs for each model. "
                "Donor readouts were refitted independently. Differences are percentage points with paired 95% spatial "
                "intervals on the reused specimens."
            ),
            "",
            "| Updates | Comparison | Four-measurement matched | Histogram matched | Paris 4 hard |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for step in BUDGETS:
        panels = {}
        for tag in ("ordinary", "masked"):
            folder = OUT if tag == "ordinary" else dest
            for arm in ("token3", "token11"):
                path = folder / "seed_79" / f"ink_{arm}_{step}.json"
                panels[tag + "_" + arm] = json.loads(path.read_text())["specimens"]
        comparisons = {}
        for a, b in (
            ("masked_token11", "masked_token3"),
            ("masked_token11", "ordinary_token11"),
            ("masked_token3", "ordinary_token3"),
        ):
            result = {}
            cells = [f"{step:,}", f"{a.replace('_', ' ')} minus {b.replace('_', ' ')}"]
            for metric, specimens in (
                ("material", DONOR_FREE),
                ("histogram", DONOR_FREE),
                ("hard", ("Paris4",)),
            ):
                rec = paired(panels[a], panels[b], metric, specimens)
                result[metric] = rec
                lo, hi = np.array(rec["interval"]) * 100
                cells.append(f"{rec['delta'] * 100:+.1f} [{lo:+.1f}, {hi:+.1f}]")
            comparisons[f"{a}_minus_{b}"] = result
            lines.append("| " + " | ".join(cells) + " |")
        output["hidden_center"][step] = comparisons
    history = json.loads((dest / "seed_79/curve_token3_token11.json").read_text())[
        "history"
    ]
    output["masked_validation"] = {}
    lines.extend(
        [
            "",
            "Held-out smooth L1 loss on patches drawn with the same masking rule, averaged over the last four validation checks at each budget.",
            "",
            "| Updates | Curvature, 3 planes | Curvature, 11 planes | Relief, 3 planes | Relief, 11 planes |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for step in BUDGETS:
        window = [r["validation"] for r in history if step - 1600 < r["step"] <= step]
        assert len(window) == 4
        losses = {
            a: np.mean([r[a] for r in window], axis=0).tolist()
            for a in ("token3", "token11")
        }
        output["masked_validation"][step] = losses
        cells = [f"{losses[a][i]:.4f}" for i in (0, 1) for a in ("token3", "token11")]
        lines.append(f"| {step:,} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "[Experiment protocol](../protocol.md) · [Scores and uncertainty](results.json)",
            "",
        ]
    )
    (dest / "report.md").write_text("\n".join(lines))
    (dest / "results.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
