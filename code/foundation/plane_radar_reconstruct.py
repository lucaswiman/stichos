"""Reconstruct mapped surface texture from translated scalar slab responses."""

import argparse
import json

import numpy as np
from plane_radar_scan import APERTURES, DATA, DIRECT, OUT, SIDE, TIMES, generator
from scipy.linalg import solve
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

CELL = 19.2
SHAPE = (len(APERTURES), 13, len(TIMES))


def operator(points, directions):
    # Coordinates relative to each beam origin in the oriented slab system (depth,y,x).
    delta = points[None, None] - APERTURES[:, None, None]
    local = delta @ directions.transpose(0, 2, 1)
    distance, lateral = local[..., 0], local[..., 1:]
    taper = np.exp(-np.square(lateral / 62.0).sum(-1) / 2) * (
        abs(lateral).max(-1) <= 96.0
    )
    sep = distance[:, :, None] - TIMES[None, None, :, None]
    depth = sum(
        w * np.exp(-0.5 * ((sep - z) / 9.6) ** 2)
        for z, w in ((-19.2, 0.25), (0, 0.50), (19.2, 0.25))
    )
    return depth * taper[:, :, None], distance, taper


def detrend(a):
    # Operate along the scan axis, preserving candidate pixels when present.
    t = TIMES / TIMES.std()
    shape = (1, 1, len(t)) + (1,) * (a.ndim - 3)
    t = t.reshape(shape)
    return a - a.mean(2, keepdims=True) - t * (a * t).mean(2, keepdims=True)


def remove_sheet(a, sheet):
    g = sheet.reshape(sheet.shape + (1,) * (a.ndim - 3))
    den = np.maximum(np.sum(g * g, axis=2, keepdims=True), 1e-8)
    return a - g * (a * g).sum(2, keepdims=True) / den


def smooth_penalty():
    identity = np.eye(SIDE**2).reshape(SIDE, SIDE, -1)
    edges = np.concatenate(
        [np.diff(identity, axis=axis).reshape(-1, SIDE**2) for axis in (0, 1)]
    )
    return edges.T @ edges


def responses(sweep, dist, taper, directions):
    # At each candidate, read the signed profile on both sides of the corresponding range.
    # Each depth band pools different randomly drawn bearings; sign orients offsets consistently.
    normals = directions[:, 0, 0]
    tilt = abs(normals)
    groups = [tilt < 1 / 3, (tilt >= 1 / 3) & (tilt < 2 / 3), tilt >= 2 / 3]
    feature = []
    residual = detrend(sweep)
    for a in (-38.4, -19.2, 0.0, 19.2, 38.4):
        idx = (
            dist + a * np.where(normals >= 0, 1.0, -1.0)[None, :, None] - TIMES[0]
        ) / CELL
        inside = (idx >= 0) & (idx <= len(TIMES) - 1)
        j = np.clip(np.floor(idx).astype(int), 0, len(TIMES) - 2)
        f = np.clip(idx - j, 0, 1)
        w = taper * inside
        for signal in (sweep, residual):
            v = (
                np.take_along_axis(signal, j, axis=2) * (1 - f)
                + np.take_along_axis(signal, j + 1, axis=2) * f
            )
            for group in groups:
                weight = w[:, group]
                denom = np.maximum(weight.sum((0, 1)), 1e-8)
                mean = (weight * v[:, group]).sum((0, 1)) / denom
                std = np.sqrt((weight * (v[:, group] - mean) ** 2).sum((0, 1)) / denom)
                feature.extend([mean, std])
    return np.stack(feature, -1)


def reconstruct(row):
    name = row["name"]
    with (
        np.load(DATA / f"{name}_sweeps.npz") as d,
        np.load(DATA / f"{name}_geometry.npz") as g,
    ):
        if not d["valid"].all():
            return False
        points, dirs = d["grid_local"], d["directions"]
        H, dist, taper = operator(points, dirs)
        sheet = detrend(H.sum(3))
        M = remove_sheet(detrend(H), sheet).reshape(-1, len(points))
        gram = M.T @ M
        penalty = (
            np.trace(gram)
            / len(points)
            * (0.15 * np.eye(len(points)) + 0.75 * smooth_penalty())
        )
        weights = solve(gram + penalty, M.T, assume_a="pos")
        norm = np.maximum(H.sum((0, 1, 2)), 1e-8)
        maps = {
            "coverage": norm,
            "geometry": np.column_stack(
                [
                    points[:, 0],
                    abs(points[:, 0]),
                    norm,
                    taper.sum((0, 1)),
                    (g["axes"][:, 0] @ g["axes"][len(points) // 2].T)[:, 1:],
                ]
            ),
        }
        count = np.prod(SHAPE)
        for source in ("medium", "large", "ct_mean", "ct_std", "ct_center", "oracle"):
            if source == "oracle":
                # The simulated instrument integrates the prescribed in-window marked texture.
                known = g["known"]
                ids = distance_transform_edt(
                    ~known, return_distances=False, return_indices=True
                )
                true = g["ink"][tuple(ids)].ravel().astype(float)
                sweep = H @ true
            else:
                scores = d[source]
                direct = scores[count:].reshape(-1, DIRECT)
                maps[source + "_direct"] = direct[:, 0]
                maps[source + "_direct_mean"] = direct.mean(1)
                maps[source + "_direct_features"] = np.column_stack(
                    [direct[:, 0], direct.mean(1), direct.std(1)]
                )
                sweep = scores[:count].reshape(SHAPE)
            roll = generator("range-control:" + name).integers(
                3, len(TIMES) - 2, size=SHAPE[:2]
            )
            signals = [("", sweep)]
            if source in ("medium", "large", "oracle"):
                signals.append(
                    (
                        "_scrambled",
                        np.take_along_axis(
                            sweep,
                            (np.arange(len(TIMES)) + roll[:, :, None]) % len(TIMES),
                            axis=2,
                        ),
                    )
                )
            for suffix, signal in signals:
                tag = source + suffix
                centered = detrend(signal)
                maps[tag + "_backprojection"] = (H * centered[:, :, :, None]).sum(
                    (0, 1, 2)
                ) / norm
                high = signal - gaussian_filter1d(signal, 1.5, axis=2, mode="nearest")
                maps[tag + "_filtered"] = (H * high[:, :, :, None]).sum(
                    (0, 1, 2)
                ) / norm
                maps[tag + "_inverse"] = weights @ remove_sheet(centered, sheet).ravel()
                if source != "oracle":
                    maps[tag + "_profiles"] = responses(signal, dist, taper, dirs)
        for k, x in maps.items():
            if not np.isfinite(x).all():
                raise ValueError(f"{name}/{k} contains nonfinite values")
        np.savez_compressed(DATA / f"{name}_maps.npz", **maps)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--bearing-test", action="store_true")
    args = parser.parse_args()
    prefix = (
        "bearing_"
        if args.bearing_test
        else "confirmation_"
        if args.confirmation
        else ""
    )
    rows = json.loads((OUT / (prefix + "windows.json")).read_text())
    usable = [r["name"] for r in rows if reconstruct(r)]
    (OUT / (prefix + "coverage.json")).write_text(
        json.dumps({"complete": usable, "attempted": len(rows)}, indent=2) + "\n"
    )
