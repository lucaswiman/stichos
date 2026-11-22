"""Plot the paired ink-ranking change when the depth-token model sees eleven planes."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plane_depth_train import OUT


def plot():
    data = json.loads((OUT / "results.json").read_text())
    fig, axes = plt.subplots(
        1, 2, sharey=True, sharex=True, figsize=(9.8, 3.65), layout="constrained"
    )
    specimens = ("PHerc0139", "PHerc0009B", "PHerc0500P2", "macro")
    for ax, metric, title in zip(
        axes,
        ("material", "histogram"),
        ("Matched on four CT measurements", "Matched on histogram score"),
        strict=True,
    ):
        ax.axvline(0.0, color="0.5", lw=1)
        for budget, jitter, color, marker in (
            ("9600", -0.12, "#267694", "o"),
            ("19200", 0.12, "#b35e26", "s"),
        ):
            values = []
            intervals = []
            for obj in specimens:
                contrast = data[budget]["rows"][f"{obj}_{metric}"]["contrasts"][
                    "token11_minus_token3"
                ]
                values.append(contrast["difference"] * 100)
                intervals.append(np.array(contrast["interval"]) * 100)
            values = np.array(values)
            lo, hi = np.array(intervals).T
            ax.errorbar(
                values,
                np.arange(len(values)) + jitter,
                xerr=[values - lo, hi - values],
                color=color,
                fmt=marker,
                markersize=5,
                lw=1.4,
                capsize=3,
                label=f"{int(budget):,} updates",
            )
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", color=".9")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(4), (*specimens[:3], "Three-specimen mean"))
    axes[0].set_ylim(3.7, -0.36)
    axes[1].legend(loc="lower right", frameon=False, ncols=2, fontsize=8)
    fig.suptitle("Ink-ranking change from 3 to 11 measured CT planes", fontsize=14)
    fig.supxlabel(
        "Difference in paired wins (percentage points), with 95% spatial bootstrap intervals",
        fontsize=10,
    )
    fig.savefig(OUT / "depth_effect.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    plot()
