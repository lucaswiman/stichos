"""Show a real CT section where tilting the view changes the footprint label."""

import json

import matplotlib.pyplot as plt
import numpy as np
import tifffile
import zarr
from matplotlib.collections import LineCollection
from paris_visible_align import (
    COARSE,
    ROOT,
    LocalVolume,
    catalogue,
    grid,
    open_volume,
    xy_axis,
)
from plane_footprint import OUT, PREVIOUS, sites
from plane_footprint_atlas import PITCH, adjacent_quads, triangles


def ink_trace(tri):
    lines = []
    for t in tri:
        if t[:, 0].min() > 0 or t[:, 0].max() < 0:
            continue
        endpoints = []
        for a, b in zip(t, np.roll(t, 1, axis=0), strict=True):
            if (a[0] >= 0) != (b[0] >= 0):
                p = a + (b - a) * a[0] / (a[0] - b[0])
                endpoints.append(p[[2, 1]])
        if len(endpoints) == 2:
            lines.append(endpoints)
    return lines


def run():
    rows = sites()
    d = np.load(OUT / "footprints.npz")
    base = ROOT / "data/s2_mesh"
    xyz = np.stack([tifffile.imread(base / f"{a}.tif") for a in "xyz"], -1)
    scale = np.asarray(json.loads((base / "meta.json").read_text())["scale"])[::-1]
    ink, known = [
        zarr.open_array(ROOT / f"data/T1_labels/{s}.zarr/2", mode="r")[:] > 127
        for s in ("inklabels", "supervision")
    ]
    marks = np.where(known, np.where(ink, 1, 2), 4).astype(np.uint8)
    thresholds = json.loads((PREVIOUS / "gate.json").read_text())["medium"]
    reads = thresholds["methods"]
    scores = np.load(PREVIOUS / "holdout_gap_medium.npz")
    lookup = dict(zip(scores["holdout_gap_ids"], scores["holdout_gap"], strict=True))
    found = False
    for i, r in enumerate(rows):
        if r["group"] != "holdout_gap" or not r["occupancy"]:
            continue
        z = lookup[r["site_id"]]
        if (
            z[0] < reads["canonical"]["half_recall"]["threshold"]
            or z[25:37].mean() >= thresholds["veto_logit"]
        ):
            continue
        center = np.array(r["xyz_coarse"])
        q = adjacent_quads(xyz, center[None])[0]
        tri, labels = triangles(xyz, q, marks, scale)
        tri = (tri[labels == 1] - center) * PITCH
        axes = d["frames"][i] @ np.asarray(r["tangent_frame_dyx"])
        for f in range(25, 37):
            lines = ink_trace(tri @ axes[f].T)
            if len(lines) and np.any(np.max(np.abs(lines), axis=(1, 2)) < 88):
                found = True
                break
        if found:
            break
    if not found:
        raise ValueError("No centrally intersecting example")
    volume = open_volume(catalogue()[COARSE], COARSE)
    volume.fetch = False
    images = []
    for v in (0, f):
        pts = grid(center, axes[v], [0.0], xy_axis(80), xy_axis(80))[0]
        loc = LocalVolume(volume, pts.min((0, 1)), pts.max((0, 1)))
        assert loc.valid(pts).all()
        images.append(loc.sample(pts))
    lo, hi = np.percentile(images, [0.5, 99.5])
    deg = np.degrees(np.arccos(d["frames"][i, f, 0, 0]))
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.4), layout="constrained")
    for ax, img, title in zip(
        axs,
        (images[0], images[1], images[1]),
        ("Original plane", f"Plane tilted {deg:.1f}°", "Tilted plane with ink mark"),
        strict=True,
    ):
        ax.imshow(
            img,
            cmap="gray",
            vmin=lo,
            vmax=hi,
            extent=(-96, 96, 96, -96),
            interpolation="nearest",
        )
        ax.set(xlim=(-96, 96), ylim=(96, -96), xticks=[], yticks=[], title=title)
        ax.plot(0, 0, marker="+", c="#62dfff", markersize=9, mew=1)
    axs[2].add_collection(LineCollection(lines, colors="#ff9b35", linewidths=1.8))
    axs[0].plot([-85, -37], [82, 82], color="white", lw=2)
    axs[0].text(
        -85,
        72,
        "48 µm",
        color="white",
        fontsize=9,
        bbox={"facecolor": "#222", "edgecolor": "none", "alpha": 0.7, "pad": 1.5},
    )
    fig.savefig(OUT / "registered_ink_crossing.png", dpi=170)
    plt.close(fig)
    print(r["site_id"], f, deg, flush=True)


if __name__ == "__main__":
    run()
