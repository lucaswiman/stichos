"""Show a representative held-out scan alongside region-weighted performance."""

import json

import matplotlib
import numpy as np
from plane_radar_evaluate import summary
from plane_radar_reconstruct import SHAPE
from plane_radar_scan import DATA, OUT, SIDE, TIMES

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def write_pooled_results(reports):
    regions = np.array(
        [site.rsplit("_", 1)[0] for r in reports for site in r["test_windows"]]
    )
    auc = {
        k: np.array([w["auc"] for r in reports for w in r["heldout"][k]["per_window"]])
        for k in reports[0]["heldout"]
    }
    result = {
        k: summary(auc[k], regions)
        for k in ("ct_and_model", "medium_sweep", "large_sweep", "sweep_ct")
    }
    for model, control in (
        ("medium_sweep", "medium_scrambled_sweep"),
        ("large_sweep", "large_scrambled_sweep"),
        ("ct_and_model", "sweep_ct"),
        ("ct_and_model", "ct_and_scrambled"),
        ("ct_and_model", "ct_and_direct"),
        ("ct_and_model", "medium_direct"),
    ):
        result[model + "_minus_" + control] = summary(
            auc[model] - auc[control], regions
        )
    (OUT / "pooled_map_auc.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    reports = [
        json.loads((OUT / (p + "localization.json")).read_text())
        for p in ("", "confirmation_", "bearing_")
    ]
    write_pooled_results(reports)
    bearing = json.loads((OUT / "bearings.json").read_text())
    primary = reports[-1]["selected_on_calibration"]
    auc = np.array([r["auc"] for r in reports[-1]["heldout"][primary]["per_window"]])
    i = np.argmin(abs(auc - np.median(auc)))
    with np.load(OUT / "bearing_heldout_maps.npz") as z:
        name = str(z["ids"][i])
        ink, known = [z[k][i].reshape(SIDE, SIDE) for k in ("ink", "known")]
        score = z[primary][i].reshape(SIDE, SIDE)
    with np.load(OUT / "bearing_test_vectors.npz") as z:
        vec = z["vectors"][np.flatnonzero(z["ids"] == name)[0]]
    with np.load(DATA / f"{name}_geometry.npz") as z:
        axes = z["axes"]
        grid = z["centers"].reshape(SIDE, SIDE, 3)
    with np.load(DATA / f"{name}_sweeps.npz") as z:
        sweep = z["medium"][: np.prod(SHAPE)].reshape(SHAPE)[0]
        angles = np.rad2deg(np.arccos(abs(z["directions"][:, 0, 0]).clip(0, 1)))
    art = np.where(known, ink.astype(int), 2)
    palette = ListedColormap(["#eeede6", "#51483e", "#b7b7b7"])
    blue, amber, navi = "#146c83", "#b05c1c", "#512c70"
    fig, panels = plt.subplots(2, 3, figsize=(13.2, 8), layout="constrained")
    ax, b, c, d, e, f = panels.ravel()
    for panel in (ax, b, c):
        panel.set(xticks=[], yticks=[], aspect="equal")
    for p in (ax, c):
        p.imshow(art, cmap=palette, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title("Published surface marks")
    ax.set_xlabel("Dark = marked ink    ·    Light = reviewed bare\nGray = unreviewed")
    ax.plot(
        [0.3, 0.3 + 50 / 19.2],
        [11.7, 11.7],
        lw=3,
        color="#15889a",
        solid_capstyle="butt",
    )
    ax.text(0.3, 11.35, "50 µm", color="#076077", weight="bold", fontsize=9)
    im = b.imshow(score, cmap="viridis", interpolation="nearest")
    b.contour(ink & known, levels=[0.5], linewidths=1, colors="white")
    b.set_title("Estimated surface ink score")
    b.set_xlabel("White line = boundary of published mark")
    fig.colorbar(im, ax=b, location="right", shrink=0.64, label="Relative score")
    world = np.einsum("nk,nkd->nd", vec, axes[:, 1:]).reshape(SIDE, SIDE, 3)
    derivatives = np.stack([np.gradient(grid, axis=a) for a in (1, 0)], axis=-1)
    uv = (np.linalg.pinv(derivatives) @ world[..., None])[..., 0]
    uv /= np.maximum(np.linalg.norm(uv, axis=-1, keepdims=True), 1e-9)
    yy, xx = np.indices(ink.shape)
    sub = np.s_[1::2, 1::2]
    c.quiver(
        xx[sub],
        yy[sub],
        uv[..., 0][sub],
        uv[..., 1][sub],
        angles="xy",
        scale_units="xy",
        scale=0.85,
        color="#00a8b5",
        width=0.010,
        pivot="mid",
    )
    c.set_title("Direction from signed returns")
    c.set_xlabel("Arrow length fixed to show direction")
    for j, color in zip((0, 2, 1), (blue, amber, navi), strict=True):
        d.plot(
            TIMES,
            sweep[j],
            "o-",
            lw=1.6,
            ms=3,
            color=color,
            label=f"{angles[j]:.0f}° tilt",
        )
    d.axvline(0, c="#999", ls=":", lw=1)
    d.set(
        title="Moving the slab",
        xlabel="Translation along slab normal (µm)",
        ylabel="Frozen transformer logit",
    )
    d.legend(frameon=False, ncols=3, fontsize=8, loc="upper center")
    x = np.arange(3)
    labels = ["First\n11 regions", "Second\n24 regions", "Final\n24 regions"]

    def draw(panel, values, color, delta, label):
        means = np.array([v["mean"] for v in values])
        bounds = np.array([v["ci"] for v in values]).T
        panel.errorbar(
            x + delta,
            means,
            yerr=abs(bounds - means),
            fmt="o",
            ms=5,
            capsize=3,
            color=color,
            label=label,
        )

    for k, color, offset, label in (
        (primary, blue, -0.13, "CT + transformer"),
        ("sweep_ct", amber, 0.13, "CT only"),
    ):
        draw(
            e,
            [r["heldout"][k]["metrics"]["auc"] for r in reports],
            color,
            offset,
            label,
        )
    e.axhline(0.5, c="#777", ls="--", lw=1)
    e.set(
        title="Within-window ink ranking",
        ylabel="AUROC",
        xticks=x,
        xticklabels=labels,
        ylim=(0.30, 0.85),
    )
    groups = [bearing[k] for k in ("test", "confirmation", "bearing_test")]
    for k, color, offset, label in (
        ("model", blue, -0.12, "Measured ranges"),
        ("scrambled", amber, 0.12, "Scrambled ranges"),
    ):
        draw(f, [g[k]["hit_over_random"] for g in groups], color, offset, label)
    f.axhline(0, c="#777", ls="--", lw=1)
    f.set(
        title="Three steps toward ink",
        ylabel="Hit rate minus random walk",
        xticks=x,
        xticklabels=labels,
        ylim=(-0.15, 0.35),
    )
    for p in (e, f):
        p.legend(frameon=False, fontsize=8, loc="upper right")
    for p in (d, e, f):
        p.spines[["right", "top"]].set_visible(False)
        p.grid(axis="y", alpha=0.2)
    fig.suptitle(
        f"Slab sweeps on PHerc. Paris 4\nMedian-AUROC window in the final test · {name} · AUROC {auc[i]:.2f}",
        fontsize=16,
    )
    fig.savefig(OUT / "radar.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
