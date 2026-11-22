"""Build and evaluate a score-blind, spatially disjoint Paris 4 confirmation cohort."""

import argparse
import json
import re

import cv2
import numpy as np
import torch
import zarr
from original_crackle_evaluate import baseline
from paris_visible_align import DATA, OUTPUT, ROOT, frame, mesh
from plane_angles import OUT, extract, score
from scipy.spatial import cKDTree


def cohort(holdout=False):
    rng = np.random.default_rng(29587 if holdout else 73194)
    chart = {
        k: zarr.open_array(ROOT / f"data/T1_labels/{k}.zarr/2", mode="r")
        for k in ("inklabels", "supervision")
    }
    old = json.loads((DATA / "published_sites.json").read_text())
    old_yx = cKDTree([r["yx"] for r in old])
    prior = json.loads((OUTPUT / "registration.json").read_text())["rows"]
    additional = json.loads((OUT / "new_regions.json").read_text()) if holdout else []
    old_xyz = cKDTree([r["xyz_coarse"] for r in prior + additional])
    additional_yx = cKDTree([r["yx"] for r in additional]) if holdout else None
    phase = 160 if holdout else 64
    geometry = mesh()
    sources, tiles = [], []
    for path in sorted((ROOT / "data").glob("crop_20230702185753*/vol_*_12288.npy")):
        y0, x0 = map(int, re.search(r"vol_y(\d+)_x(\d+)", path.name).groups())
        extent = 12288
        sl = np.s_[y0 // 4 : (y0 + extent) // 4, x0 // 4 : (x0 + extent) // 4]
        a, k = (chart[name][sl] > 127 for name in ("inklabels", "supervision"))
        im = np.load(path, mmap_mode="r")[52]
        src = len(sources)
        for iy in range(phase, a.shape[0] - 192, 256):
            for ix in range(phase, a.shape[1] - 192, 256):
                yx = np.array([y0 + 4 * iy, x0 + 4 * ix])
                if old_yx.query(yx + 384)[0] < 1800:
                    continue
                if (
                    additional_yx is not None
                    and additional_yx.query(yx + 384)[0] < 1050
                ):
                    continue
                cut = np.s_[iy : iy + 192, ix : ix + 192]
                if (a[cut] & k[cut]).sum() >= 500 and (
                    (~a[cut]) & k[cut]
                ).sum() >= 1000:
                    tiles.append((src, iy, ix, yx))
        sources.append((a, k, im))
    grid = np.stack(
        np.meshgrid(np.arange(20, 172, 4), np.arange(20, 172, 4), indexing="ij"), -1
    ).reshape(-1, 2)
    previous_tiles, regions, rows = [], [], []
    for ti in rng.permutation(len(tiles)):
        src, iy, ix, top = tiles[ti]
        if any(np.linalg.norm(top - other) < 1500 for other in previous_tiles):
            continue
        a, k, raw = sources[src]
        cut = np.s_[iy : iy + 192, ix : ix + 192]
        image = raw[iy * 4 : (iy + 192) * 4 : 4, ix * 4 : (ix + 192) * 4 : 4]

        def erode(mask, n):
            return cv2.erode(mask.astype(np.uint8), np.ones((n, n), np.uint8)).astype(
                bool
            )

        solid = erode(image > 0, 13)
        pos = grid[(erode(a[cut] & k[cut], 5) & solid)[tuple(grid.T)]]
        neg = grid[(erode(~a[cut] & k[cut], 7) & solid)[tuple(grid.T)]]
        if len(pos) < 8 or len(neg) < 8:
            continue
        groove = baseline(image.copy())[tuple(neg.T)]
        neg = neg[groove >= np.quantile(groove, 0.6)]
        region = f"r{top[0]}_{top[1]}"
        used, candidates = [], []
        for p in rng.permutation(pos):
            dist = np.linalg.norm(neg - p, axis=1)
            viable = (dist >= 16) & (dist <= 65)
            if used:
                if np.linalg.norm(np.asarray(used) - p, axis=1).min() < 18:
                    continue
                viable &= np.linalg.norm(neg[:, None] - used, axis=-1).min(1) >= 18
            if not viable.any():
                continue
            q = neg[np.flatnonzero(viable)[np.argmin(dist[viable])]]
            sites = []
            for label, point in ((1, p), (0, q)):
                yx = (top + point * 4 + 2).tolist()
                try:
                    center, axes = frame({"yx": yx}, geometry)
                except ValueError:
                    break
                if old_xyz.query(center)[0] * 2.4 < 450:
                    break
                pair = f"{region}_{len(candidates) // 2}"
                sites.append(
                    {
                        "site_id": f"{pair}_{label}",
                        "region": region,
                        "pair": pair,
                        "label": label,
                        "yx": yx,
                        "xyz_coarse": center.tolist(),
                        "tangent_frame_dyx": axes.tolist(),
                    }
                )
            if len(sites) == 2:
                candidates.extend(sites)
                used.extend([p, q])
            if len(candidates) == 8:
                break
        if len(candidates) == 8:
            rows.extend(candidates)
            previous_tiles.append(top)
            regions.append(region)
            if len(regions) == (16 if holdout else 24):
                break
    print(
        "eligible tiles",
        len(tiles),
        "selected regions",
        len(regions),
        "sites",
        len(rows),
        flush=True,
    )
    if not rows:
        raise RuntimeError("No eligible confirmation pairs")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(parents=True, exist_ok=True)
    group = "holdout" if args.holdout else "new_regions"
    key = OUT / f"{group}.json"
    if not key.exists():
        key.write_text(json.dumps(cohort(args.holdout), indent=2) + "\n")
    rows = json.loads(key.read_text())
    centers = [
        (r["site_id"], r["xyz_coarse"], np.asarray(r["tangent_frame_dyx"]) / 2.4)
        for r in rows
    ]
    extract({group: centers}, fetch=True)
    score((group,), group + "_")
