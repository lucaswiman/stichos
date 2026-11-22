"""Render measured example gaps and corresponding fixed3 inputs and scores."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paris_empty import OUT, SURFACE, area_planes
from scipy.special import expit


def main():
    with np.load(OUT / "scores.npz") as pack:
        stats = pack["off_mesh_stats"]
        confidence = expit(pack["off_mesh_logits"])
        coords = pack["off_mesh_loc"]
    score = confidence.mean(1)
    strict = np.flatnonzero(stats[:, 0] == 0)
    sparse = np.flatnonzero((stats[:, 1] > 0) & (stats[:, 1] <= 0.05))
    indices = [
        strict[np.argmin(abs(score[strict] - np.median(score[strict])))],
        strict[np.argmax(score[strict])],
        sparse[np.argmax(score[sparse])],
    ]
    data = np.load(SURFACE, mmap_mode="r")
    fig, axes = plt.subplots(
        3, 3, figsize=(9.8, 6.7), gridspec_kw={"height_ratios": (1, 1, 0.35)}
    )
    fig.subplots_adjust(
        left=0.18, top=0.81, right=0.99, bottom=0.12, hspace=0.08, wspace=0.09
    )
    fig.suptitle(
        "Ink scores on measured Paris 4 gaps",
        y=0.97,
        fontsize=15,
    )
    for col, (idx, title) in enumerate(
        zip(
            indices,
            (
                "Typical empty field",
                "Highest-scoring empty field¹",
                "Highest-scoring nearly empty field",
            ),
            strict=True,
        )
    ):
        z, y, x = map(int, coords[idx].split(","))
        raw = np.asarray(data[z - 8 : z + 9, y : y + 80, x : x + 80])
        model = area_planes(raw[[0, 8, 16]])
        scaled = (model - model.mean()) / max(1.0, model.std(ddof=1))
        for row, (a, limits, ext) in enumerate(
            (
                (model[1], (30, 135), (-96, 96, 96, -96)),
                (scaled[1], (-2.5, 2.5), (-96, 96, 96, -96)),
                (raw[:, 40, :], (30, 135), (-96, 96, 19.2, -19.2)),
            )
        ):
            ax = axes[row, col]
            ax.imshow(
                a,
                vmin=limits[0],
                vmax=limits[1],
                cmap="gray",
                interpolation="nearest",
                extent=ext,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        p31, p79 = confidence[idx]
        axes[0, col].set_title(
            f"{title}\n{100 * stats[idx, 1]:.2f}% above material cutoff\n"
            f"Ink scores   {p31:.2f} / {p79:.2f}",
            fontsize=9.5,
        )
    for ax, label in zip(
        axes[:, 0],
        ("CT intensity", "Normalized\nmodel input", "Depth section"),
        strict=True,
    ):
        ax.set_ylabel(
            label, ha="right", va="center", rotation=0, labelpad=10, fontsize=10
        )
    fig.text(
        0.08,
        0.049,
        "¹ The two empty examples also pass the stricter material cutoff. "
        "Each field spans 192 µm. Scores show seeds 31 and 79.\n"
        "The same intensity window is used in the CT and depth-section rows across all examples.",
        fontsize=9,
    )
    fig.savefig(OUT / "gap_examples.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
