"""Reliability diagrams for the donor-calibrated readers on seen-scroll test marks."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np


OUT = Path(__file__).resolve().parents[2] / "outputs/foundation"


def reliability(probabilities, ink, bins=10):
    edges = np.unique(np.quantile(probabilities, np.linspace(0, 1, bins + 1)))
    groups = np.searchsorted(edges[1:-1], probabilities)
    n = np.bincount(groups)
    predicted = np.bincount(groups, weights=probabilities) / n.clip(min=1)
    observed = np.bincount(groups, weights=ink) / n.clip(min=1)
    return predicted[n > 0], observed[n > 0], n[n > 0]


def probability_examples(run, rows, labels, objects):
    # Choose the clearest gold-standard coverage before examining predictions.
    indices = []
    for obj in ("PHerc0841", "PHerc1447"):
        eligible = np.flatnonzero(objects == obj)
        smaller_class = np.minimum((labels[eligible] == 2).sum((1, 2)), (labels[eligible] == 1).sum((1, 2)))
        indices.append(eligible[smaller_class.argmax()])
    ct = np.load(OUT / "eval_ct.npy", mmap_mode="r")
    fig, axes = plt.subplots(2, 4, figsize=(9.3, 5.25), layout="constrained")
    label_map = ListedColormap(["#a5abb0", "#ffffff", "#161616"])
    for line, ix in enumerate(indices):
        axes[line, 0].imshow(ct[ix, 32:96, 32:96, 8], cmap="gray", interpolation="nearest")
        axes[line, 0].set_ylabel(rows[ix]["object"])
        axes[line, 1].imshow(labels[ix], cmap=label_map, norm=BoundaryNorm([-.5,.5,1.5,2.5], 3), interpolation="nearest")
        for col, mode in ((2,"head"), (3,"last")):
            predictions = [np.load(run / f"{mode}_{seed}_prob.npy", mmap_mode="r")[ix] for seed in range(3)]
            prob_map = axes[line,col].imshow(np.mean(predictions, axis=0), cmap="viridis",
                                              vmin=0, vmax=1, interpolation="nearest")
        for ax in axes[line]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax,title in zip(axes[0], ("Central CT plane","Ink annotations","Frozen encoder","Final block adapted")):
        ax.set_title(title, fontsize=11)
    fig.colorbar(prob_map, ax=axes[:,2:], label="Predicted ink probability", shrink=.85)
    fig.suptitle("Held-out 64 × 64 regions · three-seed mean probabilities\n"
                 "Annotations show ink in black, background in white and unmarked CT in gray",
                 fontsize=12)
    fig.savefig(OUT / "seen_scroll_examples.png", dpi=165)
    plt.close(fig)


def main():
    run = OUT / "seen_scroll_run" / "both"
    manifest = json.loads((OUT / "manifest.json").read_text())
    lo, hi = manifest["eval_core"]
    labels = np.load(OUT / "eval_label.npy", mmap_mode="r")[:, lo:hi, lo:hi]
    objects = np.array([row["object"] for row in manifest["eval"]])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True, layout="constrained")
    for ax, obj in zip(axes, ("PHerc0841", "PHerc1447")):
        rows = objects == obj
        mask = labels[rows] > 0
        truth = labels[rows][mask] == 2
        ax.plot([0,1], [0,1], color="#777", linestyle=":", label="Perfect calibration")
        for mode, tag, color in (("head","Frozen encoder","#166481"),("last","Final block adapted","#bd5123")):
            # Each seed contributes equally. These are individual-reader outputs.
            p = np.concatenate([np.load(run / f"{mode}_{seed}_prob.npy", mmap_mode="r")[rows][mask]
                                for seed in (0,1,2)])
            predicted, observed, _ = reliability(p, np.tile(truth, 3))
            ax.plot(predicted, observed, "o-", ms=4.5, lw=1.6, color=color, label=tag)
        ax.set(aspect="equal", xlim=(0,1), ylim=(0,1), xlabel="Predicted ink probability")
        ax.set_title(f"{obj}   ·   {truth.mean():.0%} of marks are ink", fontsize=11, fontweight="bold")
        ax.grid(alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Observed fraction of marked pixels with ink")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Ink probability on scrolls included in CT pretraining\n"
                 "Calibrated on separate donor regions · ten equal-count bins · three fixed seeds",
                 fontsize=13)
    fig.savefig(OUT / "seen_scroll_calibration.png", dpi=165)
    plt.close(fig)
    probability_examples(run, manifest["eval"], labels, objects)


if __name__ == "__main__":
    main()
