"""Offset the starting range blindly and sweep back across ink and paired bare sites."""

import json

import numpy as np
import torch
from paris_visible_align import COARSE
from paris_visible_compare import fixed3_input
from plane_angles import NativeSampler
from plane_depth_probe import features
from plane_radar_scan import DATA, OUT, PITCH, TRAIN, generator, looks
from plane_scale_probe import load_net
from scipy.ndimage import distance_transform_edt

RANGE = np.arange(-12, 13) * 9.6


def run(prefix=""):
    rows = json.loads((OUT / (prefix + "windows.json")).read_text())
    net = load_net("medium", TRAIN / "medium_decay_100800.pt", "cuda")
    with np.load(TRAIN / "readout_medium_plateau.npz") as z:
        w, b = z["site_weights"], z["site_bias"]
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    sampler = NativeSampler(COARSE, 80)
    sampler.volume.fetch = True
    for i, row in enumerate(rows):
        name = row["name"]
        dest = DATA / f"{name}_range.npz"
        if dest.exists():
            continue
        rng = generator("displaced-start-v1:" + name)
        with np.load(DATA / f"{name}_geometry.npz") as g:
            indices = []
            for label in (1, 0):
                mask = g["known"] & (g["ink"] == label)
                interior = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
                pool = np.flatnonzero(interior >= min(2, interior.max()))
                indices.append(rng.choice(pool))
            centers, axes = g["centers"][indices], g["axes"][indices]
        dirs = looks("range:" + name)
        jitter = rng.uniform(-76.8, 76.8, size=2)
        sweep = (
            centers[:, None]
            + (jitter[:, None] + RANGE[None, :])[:, :, None]
            * axes[:, None, 0, :]
            / PITCH
        )
        xyz = np.repeat(sweep, len(dirs), axis=1).reshape(-1, 3)
        frames = np.broadcast_to(
            (dirs[None] @ axes[:, None])[:, None], (2, len(RANGE), len(dirs), 3, 3)
        ).reshape(-1, 3, 3)
        raw, ok = sampler.sample(xyz, np.eye(3) / PITCH, frames)
        scores = features(net, fixed3_input(raw), "legacy_joint", "cuda", 96) @ w + b
        shape = (2, len(RANGE), len(dirs))
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            jitter=jitter,
            indices=indices,
            dirs=dirs,
            valid=ok.reshape(shape),
            medium=scores.reshape(shape),
            ct=raw.mean((1, 2, 3)).reshape(shape),
            density=raw[:, 1, 10:14, 10:14].mean((1, 2)).reshape(shape),
        )
        tmp.replace(dest)
        if (i + 1) % 25 == 0:
            print("range windows", i + 1, flush=True)


if __name__ == "__main__":
    from plane_radar_scan import cohort_prefix

    run(cohort_prefix())
