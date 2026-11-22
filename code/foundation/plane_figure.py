"""Plot the paired physical-specimen tests and fixed held-chunk learning curves."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plane_ssl import OUT


def read(name):
    return json.loads((OUT / name).read_text())


def main():
    fig, axs = plt.subplots(
        1,
        3,
        figsize=(13.8, 3.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1.45]},
    )
    names = ("PHerc0139", "PHerc0009B", "PHerc0500P2")
    files = (
        "histogram_matched.json",
        "external_PHerc0009B.json",
        "external_PHerc0500P2.json",
    )
    arms = (
        ("randomrank_31_0", "Random encoder", "#767c86"),
        ("topology_all_31_9600", "Pretrained encoder", "#167871"),
    )
    material = read("material_control.json")
    for col, title in enumerate(
        ("Matched on histogram score", "Matched on four CT measurements")
    ):
        ax = axs[col]
        for tag, label, color in arms:
            for i, f in enumerate(files):
                r = (read(f)["histogram_matched"] if col == 0 else material[names[i]])[
                    "models"
                ][tag]
                mean = r["mean"]
                lo, hi = r["interval"]
                ax.errorbar(
                    mean,
                    i + (0.1 if tag.startswith("random") else -0.1),
                    xerr=[[mean - lo], [hi - mean]],
                    fmt="o",
                    capsize=3,
                    color=color,
                    label=label if i == 0 else None,
                )
        ax.axvline(0.5, ls="--", lw=1, color="#b7b7b7")
        ax.set(
            yticks=range(3),
            yticklabels=names if col == 0 else [],
            xlim=(0.35, 0.76),
            ylim=(2.4, -0.4),
            xlabel="Fraction of pairs ranked correctly",
            title=title,
        )
        if col == 0:
            ax.legend(loc="lower right", fontsize=8)
    arms = [
        ("adjacent", "Next-plane intensity"),
        ("blind", "Blind interpolation"),
        ("match", "Cross-plane matching"),
        ("texture", "Next-plane texture"),
        ("sheetblind", "Sheet interpolation"),
        ("relief", "Surface relief"),
        ("topology", "Rank-normalized curvature"),
    ]
    for tag, label in arms:
        rows = read(f"{tag}_all_31/curve.json")
        steps = np.array([r["step"] for r in rows])
        loss = np.array([r["validation"] for r in rows])
        smoothed = np.convolve(loss, np.ones(4) / 4, mode="valid")
        axs[2].plot(steps[3:], smoothed / smoothed[0], lw=1.6, label=label)
    axs[2].set(
        xlabel="Pretraining updates",
        ylabel="Validation loss / first four-check mean",
        yscale="log",
        xscale="log",
        title="Loss on held-out CT chunks",
    )
    axs[2].legend(loc="lower left", fontsize=7, ncol=2)
    for ax in axs:
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "transfer_and_learning.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
