"""Show the same candidate and reference location in the two measured CT scans."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paris_visible_compare import DATA, OUT


def main():
    case = json.loads((OUT / "visual_case/case.json").read_text())
    columns = [
        (case[key], acq)
        for key in ("positive", "negative")
        for acq in ("coarse", "fine")
    ]
    with np.load(DATA / "registered_patches.npz") as archive:
        ids = list(archive["site_ids"])
        indices = [ids.index(case[key]) for key in ("positive", "negative")]
        scans = {acq: archive["native_" + acq][indices] for acq in ("coarse", "fine")}
        depths = {acq: archive[f"native_depth_{acq}_um"] for acq in scans}
    fig, axes = plt.subplots(
        3, 4, figsize=(10.5, 5.3), gridspec_kw={"height_ratios": [3.8, 1, 1]}
    )
    fig.subplots_adjust(
        left=0.155, right=0.99, top=0.8, bottom=0.14, wspace=0.09, hspace=0.10
    )
    fig.suptitle(
        "The same papyrus in two independent CT acquisitions", y=0.98, fontsize=16
    )
    for c, (site, acq) in enumerate(columns):
        v = scans[acq][c // 2]
        lo, hi = np.percentile(scans[acq], (1, 99.7))
        mid = v.shape[-1] // 2
        z = depths[acq]
        slices = [
            v[np.argmin(abs(z))],
            v[:, mid - 1 : mid + 1].mean(1),
            v[:, :, mid - 1 : mid + 1].mean(2),
        ]
        for row, (ax, a) in enumerate(zip(axes[:, c], slices, strict=True)):
            y_range = (96, -96) if not row else (z[-1], z[0])
            ax.imshow(
                a,
                cmap="gray",
                vmin=lo,
                vmax=hi,
                extent=(-96, 96, *y_range),
                interpolation="nearest",
                aspect="equal",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                for sign in (-1, 1):
                    ax.plot([sign * 5, sign * 11], [0, 0], color="#19ded9", lw=1)
                    ax.plot([0, 0], [sign * 5, sign * 11], color="#19ded9", lw=1)
            else:
                ax.plot([0, 0], [z[0], z[0] + 4], color="#19ded9", lw=1)
                ax.plot([0, 0], [z[-1] - 4, z[-1]], color="#19ded9", lw=1)
        role = "Deposit candidate" if c < 2 else "Bare comparison"
        pitch = "2.400" if acq == "coarse" else "1.129"
        axes[0, c].set_title(f"{role} · {site}\n{pitch} µm voxels", fontsize=10)
    for ax, label in zip(
        axes[:, 0], ("Surface plane", "Section along x", "Section along y"), strict=True
    ):
        ax.set_ylabel(
            label, rotation=0, ha="right", va="center", labelpad=10, fontsize=9
        )
    fig.text(
        0.155,
        0.05,
        "Each view spans 192 µm laterally. Sections span 38.4 µm in depth. "
        "Grayscale is fixed across the two sites within each scan.",
        fontsize=9,
    )
    fig.savefig(OUT / "visual_case/registered_case.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
