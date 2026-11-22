"""Compare native and synthetically binned CT on the same optically traced ink sites."""

import json

import numpy as np
import tifffile
from ink_generalization_data import CACHE as TIFF_CACHE
from ink_generalization_data import DATA, SCALE
from plane_label_transfer import OUT
from plane_probe import CACHE, probe, score
from plane_score import draws
from sklearn.metrics import average_precision_score


def locations(i):
    folder = DATA / str(i)
    labels = np.load(folder / "class.npy", mmap_mode="r")
    groove = np.load(folder / "grooved.npy", mmap_mode="r")
    h, w = labels.shape
    y0 = h // 5 + 160 if i in (4, 5) else 32
    y, x = np.mgrid[y0 : h - 32 : 8, 32 : w - 32 : 8].reshape(2, -1)
    lab = labels[y, x]
    keep = np.flatnonzero((lab == 2) | ((lab == 1) & groove[y, x]))
    chosen = np.random.default_rng(620 + i).choice(
        keep, min(8500, len(keep)), replace=False
    )
    # Midpoint of each even native patch is half-integer, rounded to the nearest half-voxel.
    sites = np.floor(
        (np.stack([y[chosen], x[chosen]], axis=1) + 0.5) / SCALE - 0.5
    ).astype(int)
    return sites, lab[chosen] == 2


def descriptor(p):
    mu = p.mean((1, 2, 3), keepdims=True)
    sd = p.std((1, 2, 3), keepdims=True).clip(1.0)
    p = (p - mu) / sd
    values = []
    for fifths in (1, 3, 5):
        # Exact native widths 12, 36 and 60, irrespective of bin factor.
        width = p.shape[2] * fifths // 5
        start = (p.shape[2] - width) // 2
        v = p[:, :, start : start + width, start : start + width]
        dy = np.abs(np.diff(v, axis=2)).mean((2, 3))
        dx = np.abs(np.diff(v, axis=3)).mean((2, 3))
        values.extend(
            [v.mean((2, 3)), v.std((2, 3)), np.minimum(dx, dy), np.maximum(dx, dy)]
        )
        values.append(np.abs(v[:, 1] - (v[:, 0] + v[:, 2]) * 0.5).mean((1, 2))[:, None])
    return np.concatenate(values, axis=1)


def fragment(i, labels):
    loc, y = locations(i)
    np.testing.assert_array_equal(labels, y)
    layers = []
    for z in (23, 29, 35):
        p = TIFF_CACHE / str(i) / f"{z}.tif"
        if not p.exists():
            p = DATA / str(i) / f"{z}.tif"
        layers.append(tifffile.imread(p))
    out = {factor: [] for factor in (1, 2, 3)}
    for batch in np.array_split(loc, max(1, len(loc) // 100)):
        yy, xx = batch.T[:, :, None] + np.arange(-29, 31)
        p = np.stack(
            [layer[yy[:, :, None], xx[:, None, :]] for layer in layers], axis=1
        ).astype(np.float32)
        for factor, batches in out.items():
            v = (
                p
                if factor == 1
                else p.reshape(
                    len(p), 3, 60 // factor, factor, 60 // factor, factor
                ).mean((3, 5))
            )
            batches.append(descriptor(v))
    return {f: np.concatenate(arrays) for f, arrays in out.items()}


def main():
    with np.load(CACHE / "optical_sites.npz") as data:
        frag, label, blocks = (data[k] for k in ("obj", "label", "block"))
    donors = (1, 2, 6)
    ids = (*donors, 4, 5)
    data = {i: fragment(i, label[frag == i]) for i in ids}
    y = np.concatenate([label[frag == i] for i in donors])
    owner = np.concatenate(
        [
            np.full((frag == i).sum(), "PHerc0051" if i == 6 else "PHercParis2")
            for i in donors
        ]
    )
    scores = {}
    for factor in (1, 2, 3):
        model = probe(np.concatenate([data[i][factor] for i in donors]), y, owner)
        for i in (4, 5):
            scores[factor, i] = score(model, data[i][factor])
    result = {}
    for i in (4, 5):
        yt = label[frag == i]
        _, idx = np.unique(blocks[frag == i], return_inverse=True)
        n = len(np.unique(idx))
        weights = np.random.default_rng(89271).multinomial(n, np.ones(n) / n, 1000)
        boot = {f: draws(yt, scores[f, i], idx, weights) for f in (1, 2, 3)}
        result[i] = {
            "sites": len(yt),
            "ap": {
                str(round(3.24 * f, 2)): float(
                    average_precision_score(yt, scores[f, i])
                )
                for f in (1, 2, 3)
            },
            "fine_minus_coarse_ci": np.quantile(
                boot[1] - boot[3], [0.025, 0.975]
            ).tolist(),
        }
    (OUT / "optical_resolution.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
