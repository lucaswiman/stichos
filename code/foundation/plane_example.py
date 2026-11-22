"""Replay an actual PHerc0139 CT tile through the inference CLI and render the measured comparison."""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numcodecs
import numpy as np
from plane_confirm import predictions
from plane_probe import CACHE, OUT, write
from plane_rolled_donors import BUCKET, fetch, resources


def main():
    tag = "topology_all_31_9600"
    result = json.loads((OUT / "histogram_matched.json").read_text())["spatial"][
        "models"
    ][tag]
    seg = min(
        result["segments"], key=lambda g: abs(result["segments"][g] - result["mean"])
    )
    _, _, _, volume = next(r for r in resources(["PHerc0139"]) if r[1] == seg)
    d = np.load(CACHE / "confirmation_0139" / f"PHerc0139_{seg}.npz")
    tile, y, xy, g = (d[k] for k in ("tile", "y", "yx", "groove"))
    mixed = [
        t
        for t in np.unique(tile, axis=0)
        if (y[(tile == t).all(1)] == 1).sum() >= 8 and g[(tile == t).all(1)].sum() >= 8
    ]
    key = mixed[len(mixed) // 2]
    m = (tile == key).all(1)
    ref = predictions(tag, d["x"][m])
    base = BUCKET + volume.rstrip("/") + "/2/"
    meta = json.loads(fetch(base + ".zarray"))
    separator = meta.get("dimension_separator", ".")
    raw = fetch(base + separator.join(map(str, (0, *key))))
    if meta["compressor"]:
        raw = numcodecs.get_codec(meta["compressor"]).decode(raw)
    ct = np.frombuffer(raw, np.uint8).reshape(meta["chunks"])
    path = CACHE / "example"
    path.mkdir(exist_ok=True)
    np.save(path / "ct.npy", ct)
    coords = np.mgrid[26:102:2, 26:102:2].reshape(2, -1).T
    allxy = np.concatenate((xy[m], coords))
    np.savez(path / "sites.npz", zyx=np.column_stack((np.full(len(allxy), 52), allxy)))
    pitch = json.loads(fetch(BUCKET + volume.rstrip("/") + "/.zattrs"))["multiscales"][
        0
    ]["datasets"][2]["coordinateTransformations"][0]["scale"]
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("plane_detect.py")),
            str(path / "ct.npy"),
            str(path / "sites.npz"),
            str(path / "result.npz"),
            "--pitch",
            *map(str, pitch),
        ],
        check=True,
    )
    actual = np.load(path / "result.npz")["score"]
    check = actual[: m.sum()]
    delta = np.abs(check - ref)
    if not np.isfinite(delta).all() or np.corrcoef(check, ref)[0, 1] < 0.99:
        raise RuntimeError("Direct CT scoring diverged from the benchmark extractor")
    write(
        OUT / "replay.json",
        {
            "model": tag,
            "segment": seg,
            "tile": key.tolist(),
            "sites": int(m.sum()),
            "max_logit_error": float(delta.max()),
            "mean_logit_error": float(delta.mean()),
            "score_correlation": float(np.corrcoef(check, ref)[0, 1]),
            "pitch_zyx": pitch,
        },
    )
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), constrained_layout=True)
    image = ct[52]
    vmin, vmax = np.quantile(image[26:102, 26:102], [0.025, 0.975])
    for ax in axs[:2]:
        ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set(xlim=(25, 102), ylim=(102, 25))
    for yes, col, label, marker in [
        (True, "#ffb332", "Marked ink", "o"),
        (False, "#54d5f4", "Grooved bare papyrus", "s"),
    ]:
        sel = m & ((y == 1) if yes else g)
        axs[1].scatter(
            xy[sel, 1],
            xy[sel, 0],
            s=22,
            facecolors="none",
            edgecolors=col,
            marker=marker,
            lw=1.2,
            label=label,
        )
    axs[1].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.19),
        fontsize=7,
        ncol=2,
        frameon=False,
    )
    s = actual[m.sum() :].reshape(38, 38)
    show = axs[2].imshow(s, cmap="inferno", interpolation="nearest")
    fig.colorbar(show, ax=axs[2], shrink=0.7, label="Ink ranking score")
    for ax, title in zip(axs, ("Measured CT", "Reference sites", "Detector output")):
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"PHerc0139   ·   segment {seg}   ·   0.73 mm across")
    fig.savefig(OUT / "rolled_example.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
