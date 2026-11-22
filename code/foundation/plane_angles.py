"""Frozen multi-view ink scoring in native Cartesian CT at fixed physical centers."""

import argparse
import json

import numpy as np
import torch
from paris_visible_align import (
    COARSE,
    FINE,
    OUTPUT,
    ROOT,
    SUPPORT,
    LocalVolume,
    catalogue,
    open_volume,
    xy_axis,
)
from paris_visible_compare import fixed3_input
from plane_depth_probe import features
from plane_scale_probe import load_net
from scipy.spatial.transform import Rotation
from torch.nn.functional import grid_sample

OUT = ROOT / "outputs/foundation/plane_angles"
CACHE = ROOT / "data/plane_angles"
MODELS = ROOT / "outputs/foundation/plane_scale/extended"
GAPS = ROOT / "outputs/foundation/paris_empty/scores.npz"
ARMS = ("tangent", "cone15", "cone45", "isotropic", "edge_on")
VIEWS = 12
SEED = 27461
DEPTH = (-19.2, 0.0, 19.2)


def orientations():
    rng = np.random.default_rng(SEED)

    # Stratify each marginal, in shuffled order, to cover all bearings at modest cost.
    def spaced():
        return (rng.permutation(VIEWS) + rng.random(VIEWS)) / VIEWS

    roll = spaced() * np.pi / 2  # the existing readout averages all four quarter turns
    bearing = spaced() * 2 * np.pi
    quantile = spaced()
    sets = [np.eye(3)[None]]
    for cap in (0, 15, 45, 180, None):
        tilt = (
            np.full(VIEWS, np.pi / 2)
            if cap is None
            else np.arccos(1 - quantile * (1 - np.cos(np.deg2rad(cap))))
        )
        hinge = np.stack([np.zeros(VIEWS), np.cos(bearing), np.sin(bearing)], -1)
        rolled = Rotation.from_rotvec(np.eye(3)[0] * roll[:, None]).as_matrix()
        tipped = Rotation.from_rotvec(hinge * tilt[:, None]).as_matrix()
        sets.append((tipped @ rolled).transpose(0, 2, 1))
    frames = np.concatenate(sets)
    np.testing.assert_allclose(
        frames @ frames.transpose(0, 2, 1),
        np.tile(np.eye(3), (len(frames), 1, 1)),
        atol=1e-10,
    )
    return frames


def jobs():
    audit = json.loads((OUTPUT / "registration.json").read_text())
    entries = {i["site_id"]: i for i in audit["rows"] if i["status"] == "accepted"}
    matrix = np.array(audit["coarse_xyz_to_fine_xyz"])[:3, :3]
    selections = {"coarse": [], "fine": [], "gap": []}
    for sid, row in entries.items():
        axes = np.asarray(row["tangent_frame_dyx"]) / 2.4
        selections["coarse"].append((sid, row["xyz_coarse"], axes))
        selections["fine"].append((sid, row["xyz_fine_refined"], axes @ matrix.T))
    with np.load(GAPS) as archive:
        prefix = "raw_tangent_off_mesh"
        occ = archive[prefix + "_stats"][:, 1]
        for loc in archive[prefix + "_loc"][occ <= 0.05]:
            sid, dx, dz = str(loc).split(",")
            row = entries[sid]
            axes = np.asarray(row["tangent_frame_dyx"]) / 2.4
            center = (
                np.asarray(row["xyz_coarse"])
                + float(dx) * axes[2]
                + float(dz) * axes[0]
            )
            selections["gap"].append((loc, center, axes))
    return selections


class NativeSampler:
    def __init__(self, acquisition, side):
        self.volume = open_volume(catalogue()[acquisition], acquisition)
        self.volume.fetch = False
        self.frames = orientations()
        xy = xy_axis(side)
        base = np.stack(np.meshgrid(DEPTH, xy, xy, indexing="ij"), -1)
        self.offset = torch.as_tensor(base, device="cuda", dtype=torch.float32)
        corners = base[:, [0, -1]][:, :, [0, -1]].reshape(-1, 3)
        self.base_corners = corners
        edges = np.linspace(-SUPPORT / 2, SUPPORT / 2, side + 1)
        bins = np.linspace(-SUPPORT / 2, SUPPORT / 2, 25)
        overlap = np.minimum(bins[1:, None], edges[None, 1:]) - np.maximum(
            bins[:-1, None], edges[None, :-1]
        )
        self.weights = torch.as_tensor(
            np.maximum(overlap, 0) / (SUPPORT / 24), device="cuda", dtype=torch.float32
        )

    @torch.inference_mode()
    def sample(self, center, axes, frames=None):
        if frames is None:
            frames = self.frames
        centers = np.broadcast_to(np.asarray(center), (len(frames), 3))
        corners = self.base_corners @ frames @ axes + centers[:, None]
        local = LocalVolume(self.volume, corners.min((0, 1)), corners.max((0, 1)))
        raw = torch.from_numpy(local.data).to("cuda", torch.float32)[None, None]
        # Missing chunks have zero fill, which is also a valid CT intensity.
        # Sample a separate coverage mask when the bounding box has missing chunks.
        coverage = None
        if not local.present.all():
            mask = torch.from_numpy(local.present).to("cuda", torch.float32)
            for d in range(3):
                mask = mask.repeat_interleave(local.chunk_size, dim=d)
            coverage = mask[None, None]

        def gpu(x):
            return torch.as_tensor(x, dtype=torch.float32, device="cuda")

        origins = gpu(centers - local.xyz0)
        extent = gpu(np.array(local.data.shape)[::-1].copy() - 1)
        frames = gpu(frames @ axes)
        images, oks = [], []

        def sample_one(volume, grid):
            return grid_sample(volume, grid, mode="bilinear", align_corners=True)[
                0, 0
            ].reshape(-1, 3, *self.offset.shape[1:3])

        for fs, origin in zip(frames.split(8), origins.split(8), strict=True):
            q = self.offset.reshape(-1, 3) @ fs
            q = ((q + origin[:, None]) * (2 / extent) - 1).reshape(
                1, -1, *self.offset.shape[1:3], 3
            )
            patches = sample_one(raw, q)
            images.append(self.weights @ patches @ self.weights.T)
            valid = torch.ones(len(fs), dtype=torch.bool, device="cuda")
            if coverage is not None:
                valid = sample_one(coverage, q).amin((1, 2, 3)) > 0.999999
            oks.append(valid)
        return torch.cat(images).cpu().numpy(), torch.cat(oks).cpu().numpy()


def extract(selections, fetch=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    for group, centers in selections.items():
        path = CACHE / f"{group}.npz"
        if path.exists():
            with np.load(path) as old:
                if (
                    np.array_equal(old["frames"], orientations())
                    and old["ids"].tolist() == [c[0] for c in centers]
                    and old["valid"].all()
                ):
                    continue
        sampler = (
            NativeSampler(FINE, 170) if group == "fine" else NativeSampler(COARSE, 80)
        )
        sampler.volume.fetch = fetch
        images, coverage, ids = [], [], []
        for sid, center, axes in centers:
            patch, ok = sampler.sample(center, axes)
            images.append(patch)
            coverage.append(ok)
            ids.append(sid)
            if len(ids) % 20 == 0:
                print(group, len(ids), flush=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, images=images, valid=coverage, ids=ids, frames=sampler.frames)
        tmp.replace(path)


def score(groups, prefix):
    OUT.mkdir(parents=True, exist_ok=True)
    for size in ("medium", "large"):
        net = load_net(size, MODELS / f"{size}_76800.pt", "cuda")
        scores = {}
        with np.load(MODELS / f"readout_{size}.npz") as head:
            for group in groups:
                with np.load(CACHE / f"{group}.npz") as z:
                    images, valid = z["images"], z["valid"]
                    np.testing.assert_allclose(z["frames"], orientations())
                    shape = images.shape[:2]
                    flat = images.reshape(-1, 3, 24, 24)
                    logits = []
                    for batch in np.array_split(flat, (len(flat) + 383) // 384):
                        f = features(
                            net, fixed3_input(batch), "legacy_joint", "cuda", 96
                        )
                        logits.append(f @ head["site_weights"] + head["site_bias"])
                    value = np.concatenate(logits).reshape(shape)
                    scores[group] = np.where(valid, value, np.nan)
                    scores[group + "_ids"] = z["ids"]
            np.savez(OUT / f"{prefix}{size}.npz", **scores, frames=orientations())
        print(size, "scored", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("operation", choices=["all", "extract", "score"])
    operation = args.parse_args().operation
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if operation in ("all", "extract"):
        extract(jobs(), fetch=True)
    if operation in ("all", "score"):
        score(("coarse", "fine", "gap"), "")
