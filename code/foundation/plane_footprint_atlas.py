"""Intersect the real CT sampling footprints with supervised surface marks in world coordinates."""

import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
import tifffile
import zarr
from paris_visible_align import ROOT
from plane_convergence_overlap import geometry
from plane_footprint import OUT, frame_banks, key, sites
from scipy.spatial import cKDTree

PITCH = 2.4
ANCHOR = "20230702185753"
RADIUS = np.hypot(96 * np.sqrt(2), 19.2 + 9.6) / PITCH + 0.01


def clipper():
    OUT.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("plane_footprint_clip.cpp")
    lib = ROOT / "data/plane_angles/footprint_clip.so"
    if not lib.exists() or source.stat().st_mtime > lib.stat().st_mtime:
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(source),
                "-o",
                str(lib),
            ],
            check=True,
        )
    fn = ctypes.CDLL(str(lib)).intersections
    floats = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    bits = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ctypes.c_int,
        floats,
        bits,
        ctypes.c_int,
        floats,
        ctypes.c_double,
        bits,
    ]
    fn.restype = None

    def run(points, labels, axes, half):
        out = np.zeros((len(axes), 5), np.uint8)
        fn(
            len(labels),
            np.ascontiguousarray(points, np.float64),
            np.ascontiguousarray(labels, np.uint8),
            len(axes),
            np.ascontiguousarray(axes, np.float64),
            half,
            out,
        )
        return out

    # Triangle crosses the XY square despite having no vertex inside. Other test surfaces lie
    # between planes or outside the lateral square. Bits 1, 2, 4 encode ink, bare and unknown.
    tr = np.array([[[0, -200, -200], [0, -200, 200], [0, 200, 0]]], float)
    axes = np.eye(3)[None]
    assert run(tr, [1], axes, 96)[0].tolist() == [1, 1, 1, 1, 1]
    assert run(tr + [7, 0, 0], [2], axes, 96)[0].tolist() == [0, 0, 2, 2, 0]
    assert not run(tr + [0, 500, 0], [4], axes, 96).any()
    return run


def charts():
    base = ROOT / "data"
    mesh = base / "s2_mesh"
    xyz = np.stack([tifffile.imread(mesh / f"{s}.tif") for s in "xyz"], -1)
    scale = json.loads((mesh / "meta.json").read_text())["scale"][::-1]
    yield (
        ANCHOR,
        xyz,
        scale,
        [base / f"T1_labels/{s}.zarr/2" for s in ("inklabels", "supervision")],
    )
    del xyz
    metadata = json.loads((base / "oda_metadata_20261119/metadata.json").read_text())[
        "samples"
    ]["PHercParis4"]["segments"]
    for folder in sorted((base / "extended_texture").iterdir()):
        if (folder / "supervision").is_dir():
            xyz, scale, _ = geometry(folder.name, metadata[folder.name])
            yield (
                folder.name,
                xyz.transpose(1, 2, 0),
                scale,
                [folder / s for s in ("inklabels", "supervision")],
            )


def adjacent_quads(xyz, centers):
    tree = cKDTree(centers)
    by_site = [[] for _ in centers]
    for start in range(0, xyz.shape[0] - 1, 48):
        stop = min(start + 48, xyz.shape[0] - 1)
        q = np.stack(
            [
                xyz[start + dy : stop + dy, dx : xyz.shape[1] - 1 + dx]
                for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))
            ],
            axis=2,
        )
        valid = (q > 0).all((2, 3)) & np.isfinite(q).all((2, 3))
        yy, xx = np.where(valid)
        q = q[valid]
        if not len(q):
            continue
        lower, upper = q.min(1), q.max(1)
        mid = (lower + upper) / 2
        radius = np.linalg.norm(upper - lower, axis=1) / 2
        near = tree.query(mid, k=1)[0] <= RADIUS + radius
        for y, x, ids in zip(
            yy[near] + start,
            xx[near],
            tree.query_ball_point(mid[near], RADIUS + radius[near]),
            strict=True,
        ):
            for index in ids:
                by_site[index].append((y, x))
    return by_site


def triangles(xyz, coords, marks, scale):
    # Mesh knots are 20 source pixels apart. L2 annotation texels cover 4 source pixels
    # with edges at -.5, 3.5, 7.5, ... . Split every bilinear quad at each pixel boundary.
    np.testing.assert_allclose(scale, [0.05, 0.05], rtol=1e-6)
    y, x = np.array(coords).T

    def axis_nodes(k, s):
        base = (k / s + 0.5) / 4
        first = np.floor(base).astype(int)
        t = (first[:, None] + np.arange(1, 6) - base[:, None]) * 4 * s
        return np.column_stack([np.zeros(len(k)), t, np.ones(len(k))]), first

    v, v0 = axis_nodes(y, scale[0])
    u, u0 = axis_nodes(x, scale[1])
    a, b, c, d = [
        xyz[y + dy, x + dx].astype(float) for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]
    top = a[:, None] + (b - a)[:, None] * u[..., None]
    bottom = c[:, None] + (d - c)[:, None] * u[..., None]
    grid = top[:, None] + (bottom - top)[:, None] * v[:, :, None, None]
    grid00, grid01, grid10, grid11 = (
        grid[:, :-1, :-1],
        grid[:, :-1, 1:],
        grid[:, 1:, :-1],
        grid[:, 1:, 1:],
    )
    tri = np.stack([grid00, grid01, grid11, grid00, grid11, grid10], axis=-2).reshape(
        -1, 3, 3
    )
    iy = v0[:, None, None] + np.arange(6)[None, :, None]
    ix = u0[:, None, None] + np.arange(6)[None, None, :]
    labels = marks[iy, ix]
    return tri, np.repeat(labels.ravel(), 2)


def run():
    clip = clipper()
    rows = sites()
    centers = np.array([r["xyz_coarse"] for r in rows])
    axes = [frame_banks(r) @ np.asarray(r["tangent_frame_dyx"]) for r in rows]
    hits, central, segments = [], [], []
    for name, xyz, scale, paths in charts():
        near = adjacent_quads(xyz, centers)
        masks = np.zeros((len(rows), len(axes[0]), 5), np.uint8)
        center_bits = np.zeros(len(rows), np.uint8)
        if any(near):
            ink, supervised = (zarr.open_array(p, mode="r")[:] > 127 for p in paths)
            marks = np.where(supervised, np.where(ink, 1, 2), 4).astype(np.uint8)
            del ink, supervised
            for i, coords in enumerate(near):
                if not coords:
                    continue
                tri, labels = triangles(xyz, coords, marks, scale)
                positions = PITCH * (tri - centers[i])
                # Discard triangles whose axis-aligned box misses even the bounding sphere.
                distance = np.maximum(
                    np.maximum(positions.min(1), -positions.max(1)), 0
                )
                use = np.linalg.norm(distance, axis=1) <= RADIUS * PITCH
                positions, labels = positions[use], labels[use]
                masks[i] = clip(positions, labels, axes[i], 96.0)
                center_bits[i] = clip(positions, labels, np.eye(3)[None], 1.2)[0, 4]
            del marks
        print(name, "intersects", int((masks != 0).any((1, 2)).sum()), flush=True)
        hits.append(masks)
        central.append(center_bits)
        segments.append(name)
    np.savez_compressed(
        OUT / "footprints.npz",
        ids=[key(r) for r in rows],
        segments=segments,
        masks=hits,
        center=central,
        frames=[frame_banks(r) for r in rows],
    )
    for i, r in enumerate(rows):
        if r["group"] in ("new_regions", "holdout"):
            # Verify every published calibration and evaluation anchor against its own projected chart.
            assert central[0][i] & (1 if r["label"] else 2), key(r)


if __name__ == "__main__":
    run()
