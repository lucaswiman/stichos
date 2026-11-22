"""Audit prepared UV grids against their source CT and build true world-space cubes."""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import requests
from scipy.ndimage import map_coordinates
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dino_surface import ROOT, OUT, CACHE, load_patch, samples, atomic_save
sys.path.insert(0, str(ROOT / "code" / "depthscan"))
import ds_vol

BACKUP = ROOT / "data/studio-training-data/backup_extracted"
CAMPAIGN = BACKUP / "remote/home/ubuntu/donor-spirals-20260921"
PITCH = 9.6
SIDE = 96
SCANS = {
    "PHerc0841": ("PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr", 9.366),
    "PHerc1447": ("PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr", 8.64),
}


def read_json(path):
    return json.loads(path.read_text())


def source_geometry(item):
    segment, obj = item["segment"], item["object"]
    if obj == "PHerc0841":
        path = ROOT / "data/pherc0841_mesh/w00_tr"
        offset = (0, 0)
    elif obj == "PHerc1447":
        path = ROOT / "data/pherc1447_mesh" / f"{segment.split('_')[-1]}_flat"
        offset = (0, 0)
    else:
        donor = CAMPAIGN / ("814" if obj == "PHerc0814" else "9B")
        conf = read_json(donor / "full-canvases" / segment / "mapping.json")
        path = BACKUP / "remote" / conf["mesh"].lstrip("/")
        offx, offy, _, _ = conf["crop_xyxy"]
        offset = (offy, offx)
    meta = read_json(path / "meta.json")
    sc = meta["scale"]
    xyz = np.stack([tifffile.imread(path / f"{axis}.tif") for axis in "zyx"], axis=-1)
    valid = (xyz > 0).all(-1)
    return xyz, valid, sc, offset


def volume(object_name):
    existing = ROOT / "data/pherc1447_vol/0"
    if object_name in SCANS:
        path, pitch = SCANS[object_name]
        roof = ds_vol.BKT + path + "/"
    else:
        donor = CAMPAIGN / ("814" if object_name == "PHerc0814" else "9B")
        conf = read_json(donor / "config/scan.json")
        roof = conf["source_url"]
        pitch = conf["voxel_size_um"]
    url = roof + "0/"
    handle = requests.get(url + ".zarray", timeout=35)
    handle.raise_for_status()
    conf = handle.json()
    if conf["compressor"] is not None or len(set(conf["chunks"])) != 1:
        raise ValueError(f"Expected raw cubic chunks: {conf}")
    cache = existing if object_name == "PHerc1447" else CACHE / "world_chunks" / object_name
    return ds_vol.Vol(url, conf["shape"], conf["chunks"][0], str(cache)), pitch


def projected_points(item, geo, positions, pitch):
    xyz, valid, (sx, sy), offset = geo
    y, x = [item[key] + positions + shift for key, shift in zip(("y", "x"), offset)]
    if item["object"] in SCANS:
        y, x = [(v + 0.5) * (PITCH / pitch) - 0.5 for v in (y, x)]
    # Triplane UV mapping of the prepared render. Validate against measured CT.
    yy, xx = np.meshgrid(y * sy, x * sx, indexing="ij")
    uv = np.stack((yy, xx))
    pos = np.stack([map_coordinates(xyz[..., k], uv, order=1, mode="constant", cval=-1,
                                   prefilter=False) for k in range(3)], axis=-1)
    good = map_coordinates(valid.astype(np.float32), uv, order=1, mode="constant",
                           cval=0, prefilter=False) > 0.999
    return pos, good


def keys(v, low, high):
    dim = (np.asarray(v.shape) + v.C - 1) // v.C
    low = np.maximum(np.floor(low).astype(int) // v.C, 0)
    high = np.minimum((np.floor(high).astype(int) + 1) // v.C + 1, dim)
    return list(product(*(range(a, b) for a, b in zip(low, high))))


def fetch(v, wanted):
    with ThreadPoolExecutor(40) as pool:
        list(pool.map(v._get, ("/".join(map(str, k)) for k in sorted(wanted))))


def local_box(v, wanted):
    start = np.min(wanted, axis=0)
    end = np.max(wanted, axis=0) + 1
    out = np.zeros((end - start) * v.C, dtype=np.uint8)
    for chunk in wanted:
        file = Path(v.cache).joinpath(*(str(v) for v in chunk))
        if file.exists():
            corner = (np.asarray(chunk) - start) * v.C
            out[tuple(slice(v, v + out_c) for v, out_c in zip(corner, (v.C,) * 3))] =                 np.fromfile(file, dtype=np.uint8).reshape((v.C,) * 3)
        elif not file.with_name(file.name + ".404").exists():
            raise FileNotFoundError(file)
    return out, start * v.C


def clip_calc(a, wanted, coordinate):
    box, origin = local_box(a, wanted)
    return map_coordinates(box, (coordinate - origin).T, order=1,
                           mode="grid-constant", cval=0, prefilter=False)


def segments_by_object(rows):
    for obj in dict.fromkeys(r["object"] for r in rows):
        yield obj, {s: [i for i, r in enumerate(rows) if r["segment"] == s]
                    for s in dict.fromkeys(r["segment"] for r in rows if r["object"] == obj)}


def audit():
    manifest = samples()
    report = {}
    for split in ("train", "eval"):
        rows = manifest[split]
        observed = load_patch("ct", split)
        positions = np.arange(32, 96, 4)
        for obj, segments in segments_by_object(rows):
            v, pitch = volume(obj)
            todo = {}
            wanted = set()
            for name, indices in segments.items():
                geo = source_geometry(rows[indices[0]])
                for i in np.asarray(indices)[np.linspace(0, len(indices) - 1, num=4).astype(int)]:
                    pos, valid = projected_points(rows[i], geo, positions, pitch)
                    if valid.sum() < 80:
                        continue
                    kernel = keys(v, pos[valid].min(0), pos[valid].max(0))
                    # Correct for the possibly half-voxel center of a reported model tensor
                    # by comparing with each of its central 2 actual measured depth planes.
                    values = observed[i][np.ix_(positions, positions)][valid][..., 7:9]
                    wanted.update(kernel)
                    todo[int(i)] = kernel, pos[valid], values, name
            fetch(v, wanted)
            for i, (kernel, pos, ct, name) in todo.items():
                raw = np.minimum(clip_calc(v, kernel, pos), 200).astype(float)
                reference = np.minimum(ct.astype(float), 200)
                corr = [float(np.corrcoef(raw, reference[:, v])[0, 1]) for v in range(2)]
                mae = [float(np.abs(raw - reference[:, v]).mean()) for v in range(2)]
                report[name] = report.get(name, []) + [dict(index=i, r=max(corr), mae=min(mae), n=len(raw))]
            print(split, obj, "audited", len(todo), "patches", len(wanted), "needed chunks", flush=True)
    (OUT / "dino_world_registration.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, entries in report.items():
        print(f"{name}: median r {np.median([r['r'] for r in entries]):.3f}", flush=True)


def build_split(split):
    rows = samples()[split]
    ct = np.zeros((len(rows), SIDE, SIDE, SIDE), dtype=np.uint8)
    p0 = np.full((len(rows), 64, 64, 3), np.nan, dtype=np.float32)
    positions = np.arange(32, 96)
    for obj, segments in segments_by_object(rows):
        t0 = time.monotonic()
        v, pitch = volume(obj)
        todo = {}
        wanted = set()
        delta = np.arange(SIDE) * (PITCH / pitch)
        half_size = (SIDE - 1) * PITCH / (2 * pitch)
        for idx in segments.values():
            geo = source_geometry(rows[idx[0]])
            for i in idx:
                p, valid = projected_points(rows[i], geo, positions, pitch)
                if not valid.any():
                    continue
                center = (p[valid].min(axis=0) + p[valid].max(axis=0)) * 0.5
                # World XYZ is never rotated into the surface plane.
                origin = center - half_size
                local = (p - origin) * (pitch / PITCH)
                inside = valid & (local > 4).all(-1) & (local < SIDE - 5).all(-1)
                p0[i][inside] = local[inside]
                kernel = keys(v, origin, center + half_size)
                wanted.update(kernel)
                todo[i] = kernel, origin
        fetch(v, wanted)
        coords = np.stack(np.meshgrid(delta, delta, delta, indexing="ij")).astype(np.float32)
        def sample(item):
            i, (needed, origin) = item
            box, base = local_box(v, needed)
            g = coords + (origin - base).astype(np.float32)[:, None, None, None]
            return i, map_coordinates(box, g, order=1, mode="grid-constant", cval=0,
                                      prefilter=False)
        with ThreadPoolExecutor(6) as pool:
            for i, array in pool.map(sample, todo.items()):
                ct[i] = array
        print(split, obj, len(todo), "cubes", v.fetched, "downloaded in",
              round(time.monotonic() - t0, 1), "s", flush=True)
    atomic_save(CACHE / f"{split}_world_ct.npy", ct)
    atomic_save(CACHE / f"{split}_world_points.npy", p0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("audit", "cubes"))
    args = p.parse_args()
    if args.stage == "audit":
        audit()
    else:
        for split in ("train", "eval"):
            build_split(split)


if __name__ == "__main__":
    main()
