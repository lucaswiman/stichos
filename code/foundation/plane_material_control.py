"""Match nearby sites on measured CT intensity, contrast, groove response and through-plane contrast."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numcodecs
import numpy as np
from ct_cubes import BUCKET
from extended_texture_sites import fetch
from plane_confirm import bootstrap, predictions
from plane_probe import CACHE, OUT, write
from plane_rolled_donors import material_statistics, resources
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def fields(base, meta, key, slices):
    first, mid, last = slices
    n = 128**2
    codec = meta["compressor"]
    rel = meta.get("dimension_separator", ".").join(map(str, (0, *key)))
    raw = fetch(base + rel, None if codec else (first * n, (last + 1) * n - 1))
    if codec:
        raw = memoryview(numcodecs.get_codec(codec).decode(raw)).cast("B")[
            first * n : (last + 1) * n
        ]
    z = np.frombuffer(raw, np.uint8).reshape(last - first + 1, 128, 128)
    return material_statistics(z[0], z[mid - first], z[-1])


def main():
    tags = ("randomrank_31_0", "topology_all_31_9600", "topology_all_79_19200")
    results = {}
    cv2.setNumThreads(1)
    for obj in ("PHerc0139", "PHerc0009B", "PHerc0500P2"):
        store = CACHE / ("confirmation_0139" if obj == "PHerc0139" else obj)
        segs = []
        n = 0
        wins = {k: [] for k in tags}
        for _, seg, _, vol in resources([obj]):
            base = BUCKET + vol.rstrip("/") + "/2/"
            meta = json.loads(fetch(base + ".zarray"))
            mid = (meta["shape"][0] - 1) // 2 - 2
            scale = json.loads(fetch(base + "../.zattrs"))["multiscales"][0][
                "datasets"
            ][2]["coordinateTransformations"][0]["scale"][0]
            dz = round(19.2 / scale)
            with np.load(store / f"{obj}_{seg}.npz") as d:
                x, y, t, g, q = (d[k] for k in ("x", "y", "tile", "groove", "yx"))
            dest = store / (seg + "_material.npy")
            if dest.exists():
                cov = np.load(dest)
            else:
                cov = np.empty((len(y), 4), np.float32)
                keys = np.unique(t, axis=0)
                with ThreadPoolExecutor(12) as pool:
                    for tile, quality in zip(
                        keys,
                        pool.map(
                            partial(
                                fields, base, meta, slices=(mid - dz, mid, mid + dz)
                            ),
                            keys,
                        ),
                    ):
                        mask = (t == tile).all(1)
                        cov[mask] = quality[q[mask, 0], q[mask, 1]]
                np.save(dest, cov)
            cov = cov / np.maximum(cov.std(0), 1e-5)
            pred = {tag: predictions(tag, x) for tag in tags}
            for tile in np.unique(t, axis=0):
                mask = (t == tile).all(1)
                pos = np.flatnonzero(mask & (y == 1))
                neg = np.flatnonzero(mask & (y == 0) & g)
                if not len(pos) or not len(neg):
                    continue
                gap = np.abs(cov[pos, None] - cov[neg])
                valid = (gap <= 0.5).all(2)
                a, b = linear_sum_assignment(
                    (~valid) * 10000 + gap.sum(2) + cdist(q[pos], q[neg]) / 100
                )
                yes = valid[a, b]
                a, b = a[yes], b[yes]
                if not len(a):
                    continue
                for tag, v in pred.items():
                    delta = v[pos[a]] - v[neg[b]]
                    wins[tag].append(float(np.mean((delta > 0) + 0.5 * (delta == 0))))
                n += len(a)
                segs.append(seg)
        rec = {k: bootstrap(np.array(segs), np.array(v)) for k, v in wins.items()}
        rec[tags[1]]["vs_random"] = bootstrap(
            np.array(segs), np.array(wins[tags[1]]) - wins[tags[0]]
        )
        results[obj] = {"pairs": n, "tiles": len(segs), "models": rec}
        write(OUT / "material_control.json", results)
        print(obj, n, len(segs), flush=True)


if __name__ == "__main__":
    main()
