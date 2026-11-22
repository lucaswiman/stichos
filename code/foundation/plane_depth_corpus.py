"""Stage and sample physical-depth stacks from the native plane SSL source chunks."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/plane_depth_corpus"
SIDE = 24
LATERAL_UM = 8.0
DEPTHS = tuple(i * 9.6 for i in range(-5, 6))
RELATIVE = (-2.0, 0.0, 2.0)
RADIUS_UM = math.hypot(math.sqrt(2) * ((SIDE - 1) / 2) * LATERAL_UM, 48)
CANDIDATES = 8
SCROLLS = 35


def preparation(item):
    from ct_cubes import Grid, rng_for

    source, output, cache = item
    target = output / source.name
    with np.load(source) as old:
        starts, groups = old["starts"], old["groups"]
        pitch, volume = old["pitch"].item(), old["volume"].item()
        original = old["ct"]
    grid = Grid(cache / volume / "0")
    radius = math.ceil(RADIUS_UM / pitch)
    last = grid.chunks - 1 - radius
    if np.any(radius > last) or max(abs(d) for d in RELATIVE) * pitch > 48:
        raise ValueError(f"{source.stem} lacks complete support at pitch {pitch}")
    unique = np.unique(groups)
    keys = []
    rng = rng_for("physical-plane-depth-" + source.stem)
    centers = np.empty((len(starts), CANDIDATES, 3), np.float32)
    normals = np.empty_like(centers)
    shapes, origins, cuts = [], [], []
    moved, distances = [], []
    tissue = []
    gradient_axis = np.arange(-3, 4)
    pos = np.stack(np.meshgrid(*([gradient_axis] * 3), indexing="ij"), -1)
    pos = pos.reshape(-1, 3)
    central_deltas = np.eye(3, dtype=int)

    for group in unique:
        sites = np.flatnonzero(groups == group)
        source_keys = np.unique(starts[sites] // grid.chunks, axis=0)
        if len(source_keys) != 1:
            raise ValueError(f"Group {group} in {source} spans distinct source chunks")
        key = source_keys[0]
        keys.append(key)
        chunk = grid.chunk(tuple(key))
        if chunk is None:
            raise FileNotFoundError(f"Missing cached source chunk {volume} {key}")
        old_side = original.shape[-1]
        for site in sites:
            start = starts[site] - key * grid.chunks
            if not np.array_equal(
                original[site], chunk[tuple(slice(i, i + old_side) for i in start)]
            ):
                raise ValueError(f"Native source mismatch in {source} site {site}")
            requested = start + rng.integers(23, 33, size=(32, 3))
            candidates = requested.clip(radius, last)
            g = candidates[:, None] + pos
            samples = chunk[tuple(np.moveaxis(g, -1, 0))]
            plus = chunk[tuple(np.moveaxis(g[:, :, None] + central_deltas, -1, 0))]
            minus = chunk[tuple(np.moveaxis(g[:, :, None] - central_deltas, -1, 0))]
            gradients = (plus.astype(np.float32) - minus) / 2
            eig, vec = np.linalg.eigh(
                gradients.transpose(0, 2, 1) @ gradients / len(pos)
            )
            fraction = (samples > 0).mean(axis=1)
            score = (eig[:, -1] - eig[:, -2]) * fraction
            score[fraction < 0.95] -= score.max() + 1
            best = np.argsort(-score, kind="stable")[:CANDIDATES]
            chosen = candidates[best]
            centers[site] = chosen[:, ::-1]
            normals[site] = vec[best, ::-1, -1]
            moved.append(np.any(chosen != requested[best], axis=1))
            distances.extend(np.linalg.norm(chosen - requested[best], axis=1) * pitch)
            tissue.extend(fraction[best])
        zyx = centers[sites, :, ::-1]
        lo = zyx.min(axis=(0, 1)).astype(int) - radius
        hi = zyx.max(axis=(0, 1)).astype(int) + radius + 1
        centers[sites] -= lo[::-1]
        cut = chunk[tuple(slice(a, b) for a, b in zip(lo, hi))].copy()
        origins.append(key * grid.chunks + lo)
        shapes.append(cut.shape)
        cuts.append(cut.ravel())
    if len({tuple(k) for k in keys}) != len(keys):
        raise ValueError(f"Distinct groups reuse a source chunk in {source}")
    split = groups % 6 == 0
    if not split.any() or split.all():
        raise ValueError(f"Missing train or validation sites in {source}")
    stats = {
        "pitch_um": pitch,
        "volume": volume,
        "train_chunks": int(np.count_nonzero(unique % 6)),
        "validation_chunks": int((unique % 6 == 0).sum()),
        "train_sites": int((~split).sum()),
        "validation_sites": int(split.sum()),
        "candidate_centers": int(np.size(moved)),
        "shifted_centers": int(np.count_nonzero(moved)),
        "max_shift_um": float(max(distances)),
        "median_shift_um": float(np.median(distances)),
        "centers_below_95_percent_nonzero": int(
            np.count_nonzero(np.array(tissue) < 0.95)
        ),
        "source_bytes": int(sum(map(len, cuts))),
    }
    with NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as temp:
        np.savez_compressed(
            temp,
            ct=np.concatenate(cuts),
            lengths=[len(a) for a in cuts],
            shapes=shapes,
            origins=origins,
            keys=keys,
            starts=starts,
            chunk_ids=np.searchsorted(unique, groups),
            groups=groups,
            centers=centers,
            normals=normals,
            pitch=pitch,
            volume=volume,
        )
    Path(temp.name).replace(target)
    print(source.stem, stats, flush=True)
    return source.stem, stats


def prepare(path, source, cache, workers):
    files = sorted(source.glob("*.npz"))
    if len(files) != SCROLLS:
        raise ValueError(f"Expected {SCROLLS} source scrolls, found {len(files)}")
    path.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        scrolls = dict(pool.map(preparation, ((p, path, cache) for p in files)))
    (path / "audit.json").write_text(
        json.dumps(
            {
                "scrolls": scrolls,
                "level": 0,
                "side": SIDE,
                "lateral_um": LATERAL_UM,
                "depths_um": DEPTHS,
                "comparison_offsets_native_voxels": RELATIVE,
                "split_rule": "Validation groups satisfy group % 6 == 0 within each scroll",
                "native_support_overlap_voxels": 0,
                "original_crops_verified": True,
                "orientation": "Principal local CT gradient direction with random sign and random azimuth",
                "pixel_center_offsets_um": [
                    (i - (SIDE - 1) / 2) * LATERAL_UM for i in range(SIDE)
                ],
            },
            indent=2,
        )
        + "\n"
    )


class Bank:
    """Uniform scroll sampling and trilinear interpolation of native CT in physical units."""

    def __init__(self, path=OUT, device="cuda"):
        self.device = torch.device(device)
        self.ids = [[], []]
        files = sorted(Path(path).glob("*.npz"))
        if len(files) != SCROLLS:
            raise ValueError(f"Expected {SCROLLS} staged scrolls, found {len(files)}")
        self.names = [p.stem for p in files]
        centers, normals, strides, starts, pitches = [], [], [], [], []
        data_bytes = sum(
            item["source_bytes"]
            for item in json.loads((Path(path) / "audit.json").read_text())[
                "scrolls"
            ].values()
        )
        self.ct = torch.empty(data_bytes, dtype=torch.uint8, device=self.device)
        start, next_site = 0, 0
        for file in files:
            with np.load(file) as data:
                raw = data["ct"]
                stop = start + raw.size
                self.ct[start:stop].copy_(torch.from_numpy(raw))
                offsets = start + np.r_[0, np.cumsum(data["lengths"][:-1])]
                shapes = data["shapes"]
                _shape_z, shape_y, shape_x = shapes.T
                index = data["chunk_ids"]
                strides.append(
                    np.stack((np.ones_like(shape_x), shape_x, shape_x * shape_y), 1)[
                        index
                    ]
                )
                starts.append(offsets[index])
                centers.append(data["centers"])
                normals.append(data["normals"])
                pitches.append(
                    np.full(len(index), data["pitch"].item(), dtype=np.float32)
                )
                valid = data["groups"] % 6 == 0
                for split in (0, 1):
                    self.ids[split].append(np.flatnonzero(valid == split) + next_site)
                next_site += len(index)
                start = stop
        self.centers, self.normals, self.strides, self.starts, self.pitches = (
            torch.from_numpy(np.concatenate(values)).to(self.device)
            for values in (centers, normals, strides, starts, pitches)
        )
        lateral = (torch.arange(SIDE, device=self.device) - (SIDE - 1) / 2) * LATERAL_UM
        yy, xx = torch.meshgrid(lateral, lateral, indexing="ij")
        self.lateral = torch.stack((xx, yy), -1).flatten(0, 1)
        self.fixed = torch.tensor(DEPTHS, device=self.device)
        self.relative = torch.tensor(RELATIVE, device=self.device)
        self.corners = torch.tensor(
            [[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)],
            device=self.device,
        )

    @torch.no_grad()
    def batch(self, n, valid, rng, *, relative=False, return_relative=False):
        """Use the same random centers and frames in the paired fixed/relative stacks."""
        if relative and return_relative:
            raise ValueError("Choose a relative-only view or paired views")
        options = self.ids[int(valid)]
        scrolls = rng.integers(len(options), size=n)
        picked = [rng.choice(options[i]) for i in scrolls]
        candidates = rng.integers(CANDIDATES, size=n)
        theta = rng.uniform(0.0, 2 * math.pi, size=n)
        sign = rng.choice([-1.0, 1.0], size=n)
        indices, choice = (
            torch.as_tensor(a, device=self.device) for a in (picked, candidates)
        )
        angle, flip = (
            torch.as_tensor(a, dtype=torch.float32, device=self.device)
            for a in (theta, sign)
        )
        center = self.centers[indices, choice]
        normal = F.normalize(self.normals[indices, choice], dim=1) * flip[:, None]
        basis = F.one_hot(normal.abs().argmin(dim=1), num_classes=3).float()
        u = F.normalize(torch.cross(basis, normal, dim=1), dim=1)
        v = torch.cross(normal, u, dim=1)
        tangent = u * angle.cos()[:, None] + v * angle.sin()[:, None]
        bitangent = torch.cross(normal, tangent, dim=1)
        frame = torch.stack((tangent, bitangent), 1)
        pitch = self.pitches[indices]
        lateral = self.lateral.unsqueeze(0) @ frame
        origin = center[:, None] + lateral / pitch[:, None, None]
        fixed = self.fixed[None] / pitch[:, None]
        if relative:
            depths = self.relative.expand(n, -1)
        elif return_relative:
            depths = torch.cat((fixed, self.relative[[0, 2]].expand(n, -1)), dim=1)
        else:
            depths = fixed
        xyz = origin[:, None] + (depths[:, :, None] * normal[:, None])[:, :, None]
        lower = xyz.floor().long()
        frac = xyz - lower
        stride = self.strides[indices]
        flat = (lower * stride[:, None, None]).sum(-1) + self.starts[
            indices, None, None
        ]
        corners = (self.corners[None] * stride[:, None]).sum(-1)
        values = self.ct[flat[..., None] + corners[:, None, None]].float()
        weights = torch.where(
            self.corners.bool(), frac.unsqueeze(-2), 1 - frac.unsqueeze(-2)
        )
        weights = weights.prod(-1)
        result = (values * weights).sum(-1).reshape(n, -1, SIDE, SIDE)
        if return_relative:
            middle = len(DEPTHS) // 2
            return result[:, : len(DEPTHS)], result[
                :, [len(DEPTHS), middle, len(DEPTHS) + 1]
            ]
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=ROOT / "data/plane_corpus")
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "data/foundation_cubes/cache"
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.out, args.source, args.cache, args.workers)
