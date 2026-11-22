"""Prepare measured 11-plane inputs for the existing downstream ink cohorts."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numcodecs
import numpy as np
import torch
from extended_texture_sites import BASE, CT, RUN, fetch
from plane_ink_data import CACHE, DATA
from plane_rolled_donors import BUCKET, resources
from plane_ssl import SIDE, normalized

OUT = DATA / "plane_depth"
OFFSET_UM = 9.6 * np.arange(-5, 6)
THIN = [3, 5, 7]
THIN_TOLERANCE = 0.0021
DIRECTORIES = (
    "conditional_donors",
    "rolled_donors",
    "confirmation_0139",
    "PHerc0009B",
    "PHerc0500P2",
)
TILE = 128
AREA = TILE**2
GRID_Y, GRID_X = np.mgrid[-SIDE // 2 : SIDE // 2, -SIDE // 2 : SIDE // 2].astype(
    np.float32
)


def registered_chunk(base, meta, layers, tile):
    first, last = layers[[0, -1]]
    compressor = meta["compressor"]
    key = meta.get("dimension_separator", ".").join(map(str, (0, *tile)))
    window = None if compressor else (first * AREA, (last + 1) * AREA - 1)
    blob = fetch(base + key, window, missing_ok=True)
    if blob is None:
        # The historical preparation omits absent Zarr tiles entirely.
        raise FileNotFoundError(base + key)
    if compressor:
        blob = memoryview(numcodecs.get_codec(compressor).decode(blob)).cast("B")
        blob = blob[first * AREA : (last + 1) * AREA]
    return np.frombuffer(blob, np.uint8).reshape(-1, TILE, TILE)[layers - first]


def patch(planes, yx, pitch_yx):
    y, x = yx
    py, px = pitch_yx
    map_x = (x + GRID_X * 8 / px).astype(np.float32)
    map_y = (y + GRID_Y * 8 / py).astype(np.float32)
    return np.stack([cv2.remap(p, map_x, map_y, cv2.INTER_LINEAR) for p in planes])


def recover_positions(planes, old, pitch_yx, context):
    # The legacy rolled archive kept tile IDs but discarded the within-tile coordinates.
    # Match the original patches against the exact original center lattice.
    sites = np.mgrid[25:103:4, 25:103:4].reshape(2, -1).T
    py, px = pitch_yx
    map_x = sites[:, 1, None, None] + GRID_X * 8 / px
    map_y = sites[:, 0, None, None] + GRID_Y * 8 / py
    map_x = map_x.astype(np.float32).reshape(-1, SIDE)
    map_y = map_y.astype(np.float32).reshape(-1, SIDE)
    lattice = np.stack(
        [
            cv2.remap(planes[k], map_x, map_y, cv2.INTER_LINEAR).reshape(-1, SIDE, SIDE)
            for k in THIN
        ],
        axis=1,
    )
    candidates = normalized(torch.from_numpy(lattice.astype(np.float32))).numpy()
    ref = old.reshape(len(old), -1).astype(np.float32)
    vals = candidates.reshape(len(sites), -1)
    features = np.linspace(13, vals.shape[1] - 4, 16).astype(int)
    close = (
        np.abs(ref[:, None, features] - vals[None, :, features]) <= THIN_TOLERANCE
    ).all(-1)
    recovered = []
    for i, inds in enumerate(close):
        matches = np.flatnonzero(inds)
        matches = matches[(np.abs(vals[matches] - ref[i]) <= THIN_TOLERANCE).all(1)]
        if len(matches) != 1:
            raise ValueError(
                f"{context} legacy patch {i} has {len(matches)} coordinate matches"
            )
        recovered.append(tuple(sites[matches[0]]))
    return recovered


def validate(stack, reference):
    """Verify each site against its historical, separately normalized thin stack."""
    expected = (len(reference), len(OFFSET_UM), SIDE, SIDE)
    if stack.shape != expected or stack.dtype != np.uint8:
        raise ValueError(f"Expected uint8 stack of shape {expected}, got {stack.shape}")
    max_error = 0.0
    for start in range(0, len(stack), 512):
        rows = slice(start, start + 512)
        old = reference[rows].astype(np.float32)
        new = normalized(torch.from_numpy(stack[rows][:, THIN].astype(np.float32)))
        max_error = max(max_error, float(np.abs(new.numpy() - old).max()))
    # The historical cache keeps normalized inputs at half precision.
    if max_error > THIN_TOLERANCE:
        raise ValueError(f"Historical thin inputs differ by up to {max_error:.6g}")
    measured_fraction = (stack > 0).mean(axis=(-2, -1))
    return {
        "sites": len(stack),
        "thin_max_abs_error": max_error,
        "sites_with_any_plane_under_95pct_nonzero": int(
            (measured_fraction < 0.95).any(axis=1).sum()
        ),
        "all_zero_planes": int((measured_fraction == 0).sum()),
    }


def save(path, stack):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as dst:
        np.save(dst, stack)
    tmp.replace(path)


def registered_segment(stem, directories, volume, pool):
    paths = [(CACHE / d / f"{stem}.npz", OUT / d / f"{stem}.npy") for d in directories]
    cohorts = []
    for src, dest in paths:
        with np.load(src) as old:
            cohorts.append(
                (
                    dest,
                    old["tile"],
                    old["yx"] if "yx" in old.files else None,
                    old["x"][:, :3].copy(),
                )
            )
    volume = BUCKET + volume.rstrip("/") + "/"
    base = volume + "2/"
    meta = json.loads(fetch(base + ".zarray"))
    multiscale = json.loads(fetch(volume + ".zattrs"))["multiscales"][0]
    pitch = multiscale["datasets"][2]["coordinateTransformations"][0]["scale"]
    depth = meta["shape"][0]
    center = (depth - 1) // 2 - 2
    layers = np.rint(center + OFFSET_UM / pitch[0]).astype(int)
    if (
        meta["chunks"] != [depth, TILE, TILE]
        or meta["dtype"] != "|u1"
        or meta["order"] != "C"
        or meta["filters"]
        or layers[0] < 0
        or layers[-1] >= depth
        or any(a <= 0 for a in pitch)
    ):
        raise ValueError(f"Unexpected registered geometry for {stem}: {meta}, {pitch}")
    keys = {}
    stacks = []
    legacy = {}
    for idx, (dest, tiles, coords, _) in enumerate(cohorts):
        if dest.exists():
            stacks.append(np.load(dest))
            continue
        stacks.append(np.empty((len(tiles), len(layers), SIDE, SIDE), np.uint8))
        for i, tile in enumerate(tiles):
            points = keys.setdefault(tuple(tile), {})
            if coords is None:
                legacy.setdefault(tuple(tile), []).append((idx, i))
            else:
                points.setdefault(tuple(coords[i]), []).append((idx, i))

    def build(tile):
        planes = registered_chunk(base, meta, layers, tile)
        points = keys[tile]
        if tile in legacy:
            ids = legacy[tile]
            ref = np.stack([cohorts[idx][-1][i] for idx, i in ids])
            positions = recover_positions(planes, ref, pitch[1:], (stem, tile))
            for yx, pair in zip(positions, ids, strict=True):
                points.setdefault(yx, []).append(pair)
        for yx, indices in points.items():
            x = patch(planes, yx, pitch[1:])
            for idx, i in indices:
                stacks[idx][i] = x

    for _ in pool.map(build, keys):
        pass

    results = {}
    for stack, (dest, _, _, ref) in zip(stacks, cohorts, strict=True):
        check = validate(stack, ref)
        if not dest.exists():
            save(dest, stack)
        results[str(dest.relative_to(OUT))] = {
            **check,
            "native_depth_um": pitch[0],
            "layer_indices": layers.tolist(),
            "measured_offsets_um": ((layers - center) * pitch[0]).tolist(),
        }
        print(dest.relative_to(OUT), check, flush=True)
    return results


def paris_rows():
    rows = json.loads((RUN / "sites.json").read_text())["tiles"]
    overlaps = json.loads((RUN / "overlap.json").read_text())["matches"]
    excluded = {row["tile"] for row in overlaps}
    return [
        row
        for row in rows
        if row["segment"][-4:] in ("1619", "3852", "5351")
        and row["tile"] not in excluded
    ]


def paris_tile(row, pool):
    name = row["tile"]
    with np.load(CACHE / "paris_crackle" / f"{name}.npz") as old:
        good = old["known"].reshape(3, -1, 2)[0].all(1)
        ref = old["x"][: 2 * len(good), :3].reshape(-1, 2, 3, SIDE, SIDE)
        ref = ref[good].reshape(-1, 3, SIDE, SIDE)
    dest = OUT / "paris_crackle" / f"{name}.npy"
    layers = np.rint(52 + OFFSET_UM / 2.4).astype(int)
    if dest.exists():
        stack = np.load(dest)
    else:
        origin = np.asarray(row["origin_yx"])
        if (origin % TILE).any():
            raise ValueError(f"Unaligned Paris origin for {name}")
        base = f"{BASE}/{row['segment']}/{CT}/"
        meta = {"compressor": None, "dimension_separator": "/"}
        coords = np.array(row["pairs"])[good][:, [0, 2]].reshape(-1, 2)
        # No retained patch extends beyond the 512 by 512 registered tile.
        if ((coords < 10) | (coords > 501)).any():
            raise ValueError(f"Uncovered Paris site for {name}")
        tiles = list(np.ndindex(4, 4))
        fetch_tile = partial(registered_chunk, base, meta, layers)

        def load(local_tile):
            try:
                return fetch_tile(origin // TILE + local_tile)
            except FileNotFoundError:
                # Preserve the historical fill in unused chunks of the bounding tile.
                return np.zeros((len(layers), TILE, TILE), np.uint8)

        chunks = list(pool.map(load, tiles))
        planes = np.concatenate(
            [np.concatenate(chunks[k : k + 4], axis=2) for k in range(0, 16, 4)],
            axis=1,
        )
        stack = np.stack([patch(planes, yx, (9.6, 9.6)) for yx in coords])
    check = validate(stack, ref)
    if not dest.exists():
        save(dest, stack)
    print(dest.relative_to(OUT), check, flush=True)
    return str(dest.relative_to(OUT)), {
        **check,
        "pair_indices_in_plan_tile": np.flatnonzero(good).tolist(),
        "native_depth_um": 2.4,
        "layer_indices": layers.tolist(),
        "measured_offsets_um": OFFSET_UM.tolist(),
    }


def main(workers):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    files = {}
    for directory in DIRECTORIES:
        for p in sorted((CACHE / directory).glob("PHerc*.npz")):
            files.setdefault(p.stem, []).append(directory)
    if not files:
        raise FileNotFoundError(f"No existing registered cohorts in {CACHE}")
    objects = sorted({stem.split("_")[0] for stem in files})
    volumes = {f"{obj}_{seg}": volume for obj, seg, _, volume in resources(objects)}
    paris = []
    stats = {}
    with ThreadPoolExecutor(workers) as pool:
        for stem, directories in files.items():
            stats.update(registered_segment(stem, directories, volumes[stem], pool))
        for row in paris_rows():
            key, value = paris_tile(row, pool)
            paris.append(key)
            stats[key] = value
    if sum(stats[key]["sites"] for key in paris) != 2 * 861:
        raise ValueError("Unexpected number of retained Paris4 hard pairs")
    manifest = {
        "format": "uint8 N,11,24,24; unnormalized measured CT",
        "target_offsets_um": OFFSET_UM.tolist(),
        "lateral_spacing_um": 8,
        "thin_indices": THIN,
        "paris_centered_files_in_plan_order": paris,
        "files": stats,
    }
    dest = OUT / "sites.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    main(parser.parse_args().workers)
