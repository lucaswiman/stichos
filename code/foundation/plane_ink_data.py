"""Prepare label-independent CT inputs for the rolled test and optical material sites."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from plane_ssl import ROOT, SIDE, init, normalized, sample
from torch.nn import functional as F

DATA = Path(os.environ.get("PLANE_DATA_ROOT", ROOT / "data"))
CACHE = DATA / "plane_ink"
PARIS = DATA / "paris_transfer"


def paris(wide=False):
    prefix = "wide_" if wide else ""
    scale = 2 if wide else 1
    rows = json.loads((PARIS / "plan.json").read_text())["rows"]
    raw = np.load(PARIS / "ct.npy", mmap_mode="r")
    reg = np.load(PARIS / "regions.npz")
    points, valid = reg["points"], reg["geometry"]
    inputs = np.lib.format.open_memmap(
        CACHE / (prefix + "rolled.npy"),
        "w+",
        np.float16,
        (len(rows) * 144, 3, SIDE, SIDE),
    )
    masks = []
    for i, r in enumerate(rows):
        coords = torch.from_numpy(points[i].copy()[..., ::-1].copy()).cuda()
        center = coords[1].reshape(-1, 3)
        normal = F.normalize((coords[2] - coords[0]).reshape(-1, 3), dim=1)
        # Orient by a deterministic world axis. Downstream averaging removes right-angle rotations.
        ref = F.one_hot(normal.abs().argmin(1), 3).float()
        tangent = F.normalize(torch.cross(ref, normal, dim=1), dim=1)
        axes = torch.stack(
            (tangent, torch.cross(normal, tangent, dim=1), normal), dim=1
        )
        extent = (axes.abs() * axes.new_tensor([11.5, 11.5, 2.0])[:, None]).sum(1)
        extent = extent * scale + (0.5 if wide else 0)
        keep = ((center - extent >= 0) & (center + extent <= raw.shape[-1] - 1)).all(1)
        masks.append(valid[i] & keep.cpu().numpy().reshape(12, 12))
        box = torch.from_numpy(np.array(raw[i : i + 1])).cuda()
        if wide:
            box = F.avg_pool3d(box[:, None].float(), 2)[:, 0]
            center = (center - 0.5) / 2
        v = sample(
            box,
            center.nan_to_num(),
            axes.nan_to_num(),
            center.new_ones(len(center)),
            (-2.0, 0.0, 2.0),
        )
        inputs[i * 144 : (i + 1) * 144] = (
            normalized(v).nan_to_num().half().cpu().numpy()
        )
    inputs.flush()
    np.save(CACHE / (prefix + "rolled_mask.npy"), masks)


def optical(wide=False):
    prefix = "wide_" if wide else ""
    labels, tensors, objects, blocks = [], [], [], []
    d = ROOT / "data/ink_generalization"
    for i in (1, 2, 6, 3, 4, 5):

        def read(k, folder=d / str(i)):
            return np.load(folder / f"{k}.npy", mmap_mode="r")

        cls, groove = read("class"), read("grooved")
        h, w = cls.shape
        y0 = 32 if i not in (4, 5) else h // 5 + 160
        y, x = np.mgrid[y0 : h - 32 : 8, 32 : w - 32 : 8].reshape(2, -1)
        lab = cls[y, x]
        eligible = (lab == 2) | ((lab == 1) & groove[y, x])
        rng = np.random.default_rng(620 + i)
        indices = np.flatnonzero(eligible)
        sel = rng.choice(indices, min(8500, len(indices)), replace=False)
        y, x = y[sel], x[sel]
        # Native depth spacing is 3.24 µm. Six slices span 19.44 µm on either side of slice 29.
        planes = [read(z) for z in ((17, 29, 41) if wide else (23, 29, 35))]
        half = 24 if wide else 12
        patches = np.stack(
            [
                np.stack([p[a - half : a + half, b - half : b + half] for p in planes])
                for a, b in zip(y, x)
            ]
        )
        batch = torch.from_numpy(patches.astype("float32"))
        if wide:
            batch = F.avg_pool2d(batch, 2)
        tensors.append(normalized(batch).half().numpy())
        labels.extend(lab[sel] == 2)
        objects.extend([i] * len(sel))
        blocks.extend((y // 256) * 1000 + x // 256)
    np.save(CACHE / (prefix + "optical.npy"), np.concatenate(tensors))
    if not wide:
        np.savez(CACHE / "optical_sites.npz", label=labels, obj=objects, block=blocks)


if __name__ == "__main__":
    init(0)
    CACHE.mkdir(parents=True, exist_ok=True)
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--wide", action="store_true")
    args = p.parse_args()
    paris(args.wide)
    optical(args.wide)
