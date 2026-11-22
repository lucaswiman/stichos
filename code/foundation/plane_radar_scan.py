"""Translate native CT slabs along multiple randomized look directions on Paris 4."""

import argparse
import hashlib
import json

import numpy as np
import torch
import zarr
from paris_visible_align import COARSE, ROOT, frame, mesh
from paris_visible_compare import fixed3_input
from plane_angles import OUT as REGIONS
from plane_angles import NativeSampler
from plane_depth_probe import features
from plane_footprint import TRAIN
from plane_scale_probe import load_net
from scipy.spatial.transform import Rotation

OUT = REGIONS.parent / "plane_radar"
DATA = ROOT / "data/plane_radar"
PITCH = 2.4
SIDE = 13
GRID = np.arange(-(SIDE // 2), SIDE // 2 + 1) * 8  # source chart pixels
TIMES = np.arange(-8, 9) * 19.2  # microns along each plane normal
APERTURES = np.array(
    [[0, 0, 0], [0, -64, -64], [0, -64, 64], [0, 64, -64], [0, 64, 64]], float
)
DIRECT = 7


def cohort_prefix():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--confirmation", action="store_const", dest="prefix", const="confirmation_"
    )
    group.add_argument(
        "--bearing-test", action="store_const", dest="prefix", const="bearing_"
    )
    return parser.parse_args().prefix or ""


def generator(seed):
    return np.random.default_rng(
        int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little")
    )


def looks(name):
    rng = generator("sweep-v1:" + name)
    # Three randomized looks in each of four equal-solid-angle bands. Orientations
    # remain fixed during each sweep so neighboring measurements are comparable.
    n = 12
    cosine = (np.arange(n) + rng.random(n)) / n
    bearing = (np.arange(n) * np.pi * (3 - np.sqrt(5)) + rng.uniform(0, 2 * np.pi)) % (
        2 * np.pi
    )
    sign = rng.choice([-1, 1], size=n)
    theta = np.arccos(cosine * sign)
    roll = rng.uniform(0, 2 * np.pi, n)
    hinges = np.stack([np.zeros(n), np.cos(bearing), np.sin(bearing)], axis=1)
    turn = Rotation.from_rotvec(theta[:, None] * hinges).as_matrix()
    spin = Rotation.from_rotvec(roll[:, None] * np.eye(3)[0]).as_matrix()
    # Interleave tilt bands for the direct-view comparison.
    order = np.array([0, 3, 6, 9, 2, 10, 4, 8, 1, 5, 7, 11])
    return np.concatenate([np.eye(3)[None], (turn @ spin)[order].transpose(0, 2, 1)])


def fresh_regions(ink, known, previous):
    # Use nonoverlapping chart tiles, excluding the complete calibration and first test tiles.
    yx = np.array([np.array(r["region"][1:].split("_"), int) for r in previous]) // 4
    a, b = ink[:] > 127, known[:] > 127
    tiles = []
    for y in range(0, a.shape[0] - 192, 192):
        for x in range(0, a.shape[1] - 192, 192):
            if ((abs(yx - [y, x]) < 208).all(1)).any():
                continue
            sl = np.s_[y : y + 192, x : x + 192]
            if (a[sl] & b[sl]).sum() >= 400 and ((~a[sl]) & b[sl]).sum() >= 800:
                tiles.append(f"r{y * 4}_{x * 4}")
    return generator("radar-unseen-regions-v1").permutation(tiles).tolist()


def select(confirmation=False, bearing_test=False):
    geometry = mesh()
    ink, known = [
        zarr.open_array(ROOT / f"data/T1_labels/{s}.zarr/2", mode="r")
        for s in ("inklabels", "supervision")
    ]
    rows = []
    train_centers = []
    if confirmation:
        previous = json.loads((OUT / "windows.json").read_text())
        if bearing_test:
            previous += json.loads((OUT / "confirmation_windows.json").read_text())
        train_centers = [
            np.load(DATA / f"{r['name']}_geometry.npz")["centers"][SIDE**2 // 2]
            for r in previous
        ]
        groups = [
            (
                "bearing_test" if bearing_test else "confirmation",
                fresh_regions(ink, known, previous),
            )
        ]
    else:
        groups = [
            (
                s,
                sorted(
                    {
                        r["region"]
                        for r in json.loads((REGIONS / f"{f}.json").read_text())
                    }
                ),
            )
            for s, f in (("calibration", "new_regions"), ("test", "holdout"))
        ]
    for split, regions in groups:
        for region in regions:
            top = np.array(region[1:].split("_"), int)
            area = np.s_[
                top[0] // 4 : top[0] // 4 + 192, top[1] // 4 : top[1] // 4 + 192
            ]
            marks, reviewed = ink[area] > 127, known[area] > 127
            lattice = np.arange(20, 172, 9)
            points = np.stack(np.meshgrid(lattice, lattice, indexing="ij"), -1).reshape(
                -1, 2
            )
            used = []
            for p in generator("window-v1:" + region).permutation(points):
                grid = p + np.stack(
                    np.meshgrid(GRID // 4, GRID // 4, indexing="ij"), -1
                )
                target = marks[grid[..., 0], grid[..., 1]]
                valid = reviewed[grid[..., 0], grid[..., 1]]
                if valid.mean() < 0.90 or not 0.15 <= target[valid].mean() <= 0.85:
                    continue
                uv = top + 4 * p + 2
                try:
                    xyz, _ = frame({"yx": uv}, geometry)
                except ValueError:
                    continue
                if (
                    used
                    and np.linalg.norm(np.array(used) - xyz, axis=1).min() * PITCH < 450
                ):
                    continue
                if (
                    split != "calibration"
                    and np.linalg.norm(np.array(train_centers) - xyz, axis=1).min()
                    * PITCH
                    < 800
                ):
                    continue
                chart = uv + np.stack(np.meshgrid(GRID, GRID, indexing="ij"), -1)
                try:
                    geometry_at = [
                        frame({"yx": yx}, geometry) for yx in chart.reshape(-1, 2)
                    ]
                except ValueError:
                    continue
                name = f"{region}_{len(used)}"
                rows.append(
                    {"name": name, "region": region, "split": split, "yx": uv.tolist()}
                )
                centers, axes = map(np.stack, zip(*geometry_at, strict=True))
                np.savez(
                    DATA / f"{name}_geometry.npz",
                    centers=centers,
                    axes=axes,
                    known=valid,
                    ink=target,
                )
                used.append(xyz)
                if split == "calibration":
                    train_centers.append(xyz)
                if len(used) == (2 if confirmation else 3):
                    break
            if confirmation and len({r["region"] for r in rows}) >= 24:
                break
    filename = (
        "bearing_windows.json"
        if bearing_test
        else "confirmation_windows.json"
        if confirmation
        else "windows.json"
    )
    (OUT / filename).write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def scan(row, sampler, models):
    name = row["name"]
    dest = DATA / f"{name}_sweeps.npz"
    if dest.exists():
        return
    with np.load(DATA / f"{name}_geometry.npz") as g:
        centers, axes = g["centers"], g["axes"]
    mid = len(centers) // 2
    origin, basis = centers[mid], axes[mid]
    directions = looks(name)
    coords = (
        APERTURES[:, None, None, :]
        + directions[None, :, None, 0, :] * TIMES[None, None, :, None]
    )
    sweep = (coords.reshape(-1, 3) @ basis) / PITCH + origin
    sf = (
        np.broadcast_to(
            directions[None, :, None, :, :], (*coords.shape[:-1], 3, 3)
        ).reshape(-1, 3, 3)
        @ basis
    )
    direct = np.repeat(centers, DIRECT, axis=0)
    df = (directions[None, :DIRECT] @ axes[:, None]).reshape(-1, 3, 3)
    centers_all = np.concatenate([sweep, direct])
    frames = np.concatenate([sf, df])
    raw, valid = sampler.sample(centers_all, np.eye(3) / PITCH, frames)
    x = fixed3_input(raw)
    values = {
        "valid": valid,
        "ct_mean": raw.mean((1, 2, 3)),
        "ct_center": raw[:, 1, 10:14, 10:14].mean((1, 2)),
        "ct_std": raw.std((1, 2, 3)),
        "directions": directions,
        "grid_local": ((centers - origin) @ basis.T) * PITCH,
    }
    for size, (net, w, b) in models.items():
        f = features(net, x, "legacy_joint", "cuda", 96)
        values[size] = f @ w + b
    temp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **values)
    temp.replace(dest)


def main(confirmation=False, bearing_test=False):
    confirmation = confirmation or bearing_test
    OUT.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    path = OUT / (
        "bearing_windows.json"
        if bearing_test
        else "confirmation_windows.json"
        if confirmation
        else "windows.json"
    )
    rows = (
        json.loads(path.read_text())
        if path.exists()
        else select(confirmation, bearing_test)
    )
    print(
        "windows",
        {s: sum(r["split"] == s for r in rows) for s in {r["split"] for r in rows}},
        flush=True,
    )
    sampler = NativeSampler(COARSE, 80)
    sampler.volume.fetch = True
    models = {}
    for size in ("medium", "large"):
        net = load_net(size, TRAIN / f"{size}_decay_100800.pt", "cuda")
        with np.load(TRAIN / f"readout_{size}_plateau.npz") as z:
            models[size] = (net, z["site_weights"], z["site_bias"])
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    for i, r in enumerate(rows):
        scan(r, sampler, models)
        if (i + 1) % 10 == 0:
            print("scanned", i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--bearing-test", action="store_true")
    args = parser.parse_args()
    main(args.confirmation, args.bearing_test)
