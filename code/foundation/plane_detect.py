"""Rank ink texture at supplied sheet locations in a raw CT volume or registered CT layer stack."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from plane_ssl import OUT, PlaneEncoder, equalized, normalized
from scipy.ndimage import map_coordinates
from torch import nn

WEIGHTS = OUT / "rolled_texture.pt"


def open_detector(weights, device):
    saved = torch.load(weights, map_location=device, weights_only=True)
    net = PlaneEncoder().to(device).eval()
    net.load_state_dict(saved["net"])
    net.rank_input = saved.get("rank_input", False)
    head = nn.Linear(saved["head"]["weight"].shape[1], 1).to(device).eval()
    head.load_state_dict(saved["head"])
    return net, head


@torch.inference_mode()
def logits(net, head, x):
    def view(v):
        f = net.features(equalized(v) if net.rank_input else v)
        return torch.cat(
            [
                f[:, :, 5:7, 5:7].mean((2, 3)),
                f[:, :, 3:9, 3:9].mean((2, 3)),
                f.mean((2, 3)),
            ],
            1,
        )

    multi = [
        torch.stack([view(v.rot90(k, (-2, -1))) for k in range(4)]).mean(0)
        for v in x.split(3, dim=1)
    ]
    return head(torch.cat(multi, 1))[:, 0]


def unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-7:
        raise ValueError("Each site needs a nonzero physical direction")
    return v / length


def patch(volume, center, normal, row, pitch, views_count=2):
    if not np.isfinite(center).all():
        return None
    normal = unit(normal)
    if row is None:
        row = np.eye(3)[np.argmin(np.abs(normal))]
    row = unit(row - normal * np.dot(normal, row))
    # Here vector components are z,y,x, whose order reverses the Cartesian cross product.
    column = np.cross(normal, row)
    v, u = np.mgrid[-12:12, -12:12]
    views = []
    for spacing, depth in ((8.0, 19.2), (16.0, 38.4))[:views_count]:
        tangents = spacing * (row[:, None, None] * v + column[:, None, None] * u)
        coord = (
            center[:, None, None, None]
            + (
                tangents[:, None]
                + normal[:, None, None, None]
                * np.array([-depth, 0, depth])[None, :, None, None]
            )
            / pitch[:, None, None, None]
        )
        chart = np.allclose(normal, [1, 0, 0]) and np.allclose(row, [0, 1, 0])
        if chart:
            coord[0] = np.rint(coord[0])
        lo = np.floor(coord.min(axis=(1, 2, 3))).astype(int)
        hi = np.ceil(coord.max(axis=(1, 2, 3))).astype(int) + 1
        if np.any(lo < 0) or np.any(hi > volume.shape):
            return None
        box = np.asarray(volume[tuple(slice(i, j) for i, j in zip(lo, hi))])
        local = coord - lo[:, None, None, None]
        if chart:
            if box.dtype not in (np.uint8, np.uint16, np.float32):
                box = box.astype("float32")
            mapped = []
            for d in range(3):
                layer = box[int(local[0, d, 0, 0])]
                mapped.append(
                    cv2.remap(
                        layer,
                        local[2, d].astype("float32"),
                        local[1, d].astype("float32"),
                        cv2.INTER_LINEAR,
                    )
                )
            a = np.stack(mapped)
        else:
            a = map_coordinates(box, local, order=1, prefilter=False)
        if not np.isfinite(a).all() or np.mean(a > 0) <= 0.95:
            return None
        views.append(normalized(torch.from_numpy(a[None].astype("float32")))[0])
    return torch.cat(views, dim=0).half().float()


def detect(volume, sites, pitch, weights, device):
    pts = sites["zyx"]
    if pts.ndim != 2 or pts.shape[1] != 3 or volume.ndim != 3:
        raise ValueError("Expected a z,y,x volume and an N by 3 site array")
    pitch = np.asarray(pitch)
    if pitch.shape != (3,) or not np.all(np.isfinite(pitch) & (pitch > 0)):
        raise ValueError("Provide positive z,y,x pitches in micrometers")
    n = len(pts)
    normals = (
        sites["normal_zyx"]
        if "normal_zyx" in sites
        else np.broadcast_to([1.0, 0.0, 0.0], (n, 3))
    )
    rows = sites.get("row_zyx", None)
    if normals.shape != (n, 3) or (rows is not None and rows.shape != (n, 3)):
        raise ValueError("Provide one direction per site")
    net, head = open_detector(weights, device)
    scores = np.full(n, np.nan, np.float32)
    for i in range(0, n, 128):
        batch = []
        ids = []
        for j in range(i, min(i + 128, n)):
            a = patch(
                volume,
                pts[j],
                normals[j],
                None if rows is None else rows[j],
                pitch,
                head.in_features // 144,
            )
            if a is not None:
                batch.append(a)
                ids.append(j)
        if batch:
            scores[ids] = logits(net, head, torch.stack(batch).to(device)).cpu().numpy()
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "volume",
        type=Path,
        help="Measured CT saved as a three-dimensional .npy in z,y,x order",
    )
    p.add_argument(
        "sites",
        type=Path,
        help=".npz with zyx centers in voxel coordinates. Supply unit physical normal_zyx for Cartesian CT and optional row_zyx. Planar layers default to +z normal.",
    )
    p.add_argument(
        "output", type=Path, help="Output .npz with zyx, valid and uncalibrated score"
    )
    p.add_argument(
        "--pitch", type=float, nargs=3, required=True, metavar=("Z", "Y", "X")
    )
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    with np.load(a.sites) as sites:
        z = detect(
            np.load(a.volume, mmap_mode="r"), sites, a.pitch, a.weights, a.device
        )
        np.savez_compressed(a.output, zyx=sites["zyx"], score=z, valid=np.isfinite(z))
