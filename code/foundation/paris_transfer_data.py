"""Prepare registered native donors and masked Paris 4 evaluation windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import requests
from scipy.ndimage import map_coordinates
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dinovol_patch_compare import VOLUMES, mesh_data, ph841_candidates
from dino_prototype0841 import interpolate_mesh
from dino_world import ds_vol, fetch, local_box
from dino_surface import OUT, ROOT
from train_cubes import atomic, write_json

WORK = ROOT / "data/paris_transfer"
OUTPUT = OUT / "paris_transfer"
SIDE = 120
DEPTHS = (-57.6, 0.0, 57.6)
UV_SIZE = 12
RADIUS = UV_SIZE // 2
BLOCK = 384
SHIFTS = ((0, -64), (0, 64))
MIN_CERTAINTY = 64
MAX_DONOR_BLOCKS = 24
MAX_TARGET_BLOCKS = 40
PUBLIC = ds_vol.BKT
SPECS = [
    ("donor", "0814_46527", "PHerc0814", "20260226000000-46527_2um_try2", "20260309142202", "2.399", "2.399"),
    ("donor", "1667_w028", "PHerc1667", "20251208130119-w028_20251208130119156_flatboi",
     "20251217075048", "2.399", "2.399"),
    ("target", "Paris4_w01", "PHercParis4", "20230702185753", "20260411134726", "2.4", "2.400"),
    ("target", "Paris4_w00", "PHercParis4", "20231016151002", "20260411134726", "2.4", "2.400"),
]


def retrieve(url, dest):
    if dest.is_file():
        return
    for attempts in range(4):
        try:
            response = requests.get(url, timeout=50)
            response.raise_for_status()
            atomic(dest, lambda f: f.write(response.content))
            return
        except requests.RequestException:
            if attempts == 3:
                raise


def region_path(row):
    _, name, obj, segment, scan, pitch, vol_pitch = row
    root = f"{obj}/segments/{segment}/"
    mesh = root + f"mesh/{segment[:14]}-on-{scan}-{pitch}um.tifxyz/"
    labels = root + f"ink-labels/{pitch}um-volume-{scan}/20260918/"
    ct = f"{obj}/volumes/{scan}-{vol_pitch}um-0.2m-78keV-masked.zarr"
    return WORK / "source" / name, mesh, labels, ct


def resources(spec, geometry=True, label_names=()):
    disk, mesh, labels, ct = region_path(spec)
    todo = []
    if geometry and spec[1] != "Paris4_w01":
        todo += [(PUBLIC + mesh + f, disk / "mesh" / f) for f in ("meta.json", "x.tif", "y.tif", "z.tif")]
    for name in label_names:
        path = f"{name}.zarr/2/"
        if spec[1] == "Paris4_w01":
            continue
        todo += [(PUBLIC + labels + path + f, disk / path / f) for f in ("zarr.json", "c/0/0")]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda job: retrieve(*job), todo))
    return disk, mesh, labels, ct


def raw_label(spec, kind):
    disk, _, _, _ = region_path(spec)
    if spec[1] == "Paris4_w01":
        disk = ROOT / "data/T1_labels"
    array = zarr.open_array(str(disk / f"{kind}.zarr/2"), mode="r")
    if spec[1] != "Paris4_w01" and tuple(array.cdata_shape) != (1, 1):
        # Main cohorts release one top-level shard per 2D array.
        meta = json.loads((disk / f"{kind}.zarr/2/zarr.json").read_text())
        if any(n > c for n, c in zip(meta["shape"], meta["chunk_grid"]["configuration"]["chunk_shape"])):
            raise ValueError(f"{spec[1]}: expected one complete public label shard")
    return array


def query(y, x, geom, pitch):
    xyz, valid, normals, scale = geom
    yx = np.stack(np.meshgrid(np.arange(y - RADIUS, y + RADIUS),
                              np.arange(x - RADIUS, x + RADIUS), indexing="ij"))
    uv = (4 * yx + 1.5) * scale[:, None, None]
    ok = map_coordinates(valid, uv, order=1, mode="constant", cval=0, prefilter=False) > .999
    if not ok.any():
        return
    pos = interpolate_mesh(xyz, uv)
    axis = interpolate_mesh(normals, uv)
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-9)
    bbox = (pos[ok].min(0), pos[ok].max(0))
    start = np.rint((bbox[0] + bbox[1] - (SIDE - 1)) / 2).astype(int)
    points = (pos - start)[None] + np.asarray(DEPTHS)[:, None, None, None] * axis[None] / pitch
    keep = ok & ((points >= 3.5) & (points <= SIDE - 4.5)).all(axis=(0, 3))
    if keep.sum() >= MIN_CERTAINTY:
        return start, points.astype(np.float32), keep


def window(y, x):
    return np.s_[y - RADIUS:y + RADIUS, x - RADIUS:x + RADIUS]


def candidates(mask, area, rng):
    """Order fixed lattice sites before applying the certainty eligibility rule."""
    y0, y1, x0, x1 = area
    groups = {}
    for y in range(y0 + RADIUS, y1 - RADIUS, 24):
        for x in range(x0 + RADIUS, x1 - RADIUS, 24):
            if mask[window(y, x)].sum() >= MIN_CERTAINTY:
                groups.setdefault((y // BLOCK, x // BLOCK), []).append((y, x))
    keys = sorted(groups)
    for k in rng.permutation(len(keys)):
        block = keys[k]
        pts = groups[block]
        yield block, [pts[i] for i in rng.permutation(len(pts))]


def donor0841():
    path, shape, _, pitch = VOLUMES["0841"]
    rows = []
    for row, geom, mask, ink in ph841_candidates():
        rows.append((row | dict(role="donor", cohort=row["role"], object="PHerc0841", pitch_um=pitch,
                                volume=path, shape=shape), geom, mask, ink))
    if len(rows) < 10:
        raise ValueError("Expected existing physically registered fine 0841 donor windows")
    return rows


def cohort(spec, seed, prior_target):
    role, name, obj, segment, _, pitch_text, _ = spec
    pitch = float(pitch_text)
    disk, mesh_path, label_path, ct = resources(
        spec, label_names=("supervision", "inklabels") if role == "donor" else ("supervision",))
    shape_path = disk / "volume_0_zarray.json"
    retrieve(PUBLIC + ct + "/0/.zarray", shape_path)
    za = json.loads(shape_path.read_text())
    if za["compressor"] is not None or za["chunks"] != [128, 128, 128] or za["dtype"] != "|u1":
        raise ValueError("Expected the native uncompressed uint8 volume")
    geo_dir = ROOT / "data/s2_mesh" if name == "Paris4_w01" else disk / "mesh"
    xyz, valid, norms, scale = mesh_data(geo_dir)
    geom = xyz, valid.astype(np.float32), norms, scale
    cert = np.asarray(raw_label(spec, "supervision")) > 0
    if not np.all(np.abs((np.asarray(cert.shape) - .5) * 4 * scale - xyz.shape[:2]) < 4):
        raise ValueError(f"Released label dimensions and mesh scale disagree: {name}, {cert.shape}, {xyz.shape}")
    ink = np.asarray(raw_label(spec, "inklabels")) > 0 if role == "donor" else None
    print(name, "public label/mesh geometry", cert.shape, xyz.shape[:2], "certainty", int(cert.sum()), flush=True)
    area = (896, 3968, 3584, 6656) if name == "Paris4_w01" else (0, cert.shape[0], 0, cert.shape[1])
    rng = np.random.default_rng(seed)
    all_rows, n = [], 0
    for block, pts in candidates(cert, area, rng):
        for y, x in pts:
            aligned = query(y, x, geom, pitch)
            if aligned is None:
                continue
            known = cert[window(y, x)] & aligned[2]
            controls = []
            mark = None
            if role == "donor":
                mark = ink[window(y, x)]
                if min((known & mark).sum(), (known & ~mark).sum()) < 12:
                    continue
            else:
                if any((np.abs(aligned[0] - start) < SIDE).all() for start in prior_target):
                    continue
                for dy, dx in SHIFTS:
                    shifted = query(y + dy, x + dx, geom, pitch)
                    if shifted is None or (np.abs(shifted[0] - aligned[0]) < SIDE).all():
                        break
                    known &= shifted[2]
                    controls.append(((dy, dx), shifted))
                if len(controls) != len(SHIFTS):
                    continue
            if known.sum() < MIN_CERTAINTY:
                continue
            desc = dict(role=role, object=obj, cohort=name, segment=segment, pitch_um=pitch,
                        yx=[y, x], block=list(block), volume=ct, shape=za["shape"],
                        mesh_source=PUBLIC + mesh_path, labels_source=PUBLIC + label_path)
            all_rows.append((desc, aligned, known, mark))
            if role == "target":
                prior_target.append(aligned[0])
                for (dy, dx), shifted in controls:
                    all_rows.append((desc | dict(role="shifted", yx=[y + dy, x + dx], target_yx=[y, x],
                                                 shift_yx=[dy, dx]), shifted, None, None))
            n += 1
            break
        if n >= (MAX_DONOR_BLOCKS if role == "donor" else MAX_TARGET_BLOCKS):
            break
    print(name, "locked", n, "spatial blocks", flush=True)
    if n < 6:
        raise ValueError(f"Insufficient registered blocks: {name} {n}")
    return all_rows


def exact_chunks(start, shape):
    stop = start + SIDE
    if (start < 0).any() or (stop > shape).any():
        raise ValueError(f"Cube outside volume: {start}, {shape}")
    low, hi = start // 128, (stop - 1) // 128 + 1
    return [(z, y, x) for z in range(low[0], hi[0]) for y in range(low[1], hi[1])
            for x in range(low[2], hi[2])]


def previous_caches(name, rel):
    if name == "PHerc0841":
        return [ROOT / "data/dinovol_patch/ct_0841", ROOT / "data/native1451/PHerc0841/0"]
    if name == "PHercParis4":
        return [ROOT / "data/s2_ct", ROOT / "data/dinovol_patch/ct_Paris4"]
    return [ROOT / "data/foundation_cubes/cache" / rel / "0"]


def read_ct(rows):
    part = WORK / "ct.part.npy"
    out = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(len(rows), SIDE, SIDE, SIDE))
    for rel in dict.fromkeys(row["volume"] for row in rows):
        group = [(i, row) for i, row in enumerate(rows) if row["volume"] == rel]
        name = group[0][1]["object"]
        shape = np.asarray(group[0][1]["shape"])
        folder = WORK / "chunks" / name
        vol = ds_vol.Vol(PUBLIC + rel + "/0/", shape, 128, str(folder))
        wanted = [(i, np.asarray(row["start_zyx"]), exact_chunks(np.asarray(row["start_zyx"]), shape))
                  for i, row in group]
        needed = {k for _, _, keys in wanted for k in keys}
        for key in sorted(needed):
            tail = Path(*map(str, key))
            dst = folder / tail
            if dst.exists():
                continue
            for old in previous_caches(name, rel):
                orig = old / tail
                if orig.is_file() and orig.stat().st_size == 128**3:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.symlink_to(orig)
                    break
        new = sum(not (folder / Path(*map(str, key))).exists() for key in needed)
        print(name, len(group), "cubes,", len(needed), "chunks;", new, "new", flush=True)
        if new > (1500 if name == "PHercParis4" else 900):
            raise ValueError(f"Unexpectedly large native download {name}: {new} chunks")
        fetch(vol, needed)
        for i, start, keys in wanted:
            box, origin = local_box(vol, keys)
            cube = box[tuple(slice(k, k + SIDE) for k in start - origin)]
            if cube.shape != (SIDE,) * 3 or np.count_nonzero(cube) < cube.size * .05:
                raise ValueError(f"Native cube missing papyrus/correct support at {rows[i]}")
            out[i] = cube
        out.flush()
    del out
    part.replace(WORK / "ct.npy")


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    rows = donor0841()
    prior_target = []
    for i, spec in enumerate(SPECS):
        rows.extend(cohort(spec, 556407 + i, prior_target))
    relationships = {}
    records = []
    for i, (row, geom, known, _) in enumerate(rows):
        key = (row["cohort"], tuple(row.get("target_yx", row["yx"])))
        row = row | dict(index=i, start_zyx=geom[0].tolist())
        if row["role"] == "target":
            relationships[key] = i
        if row["role"] == "shifted":
            row["pair"] = relationships[key]
        records.append(row)
    plan = dict(cube_side=SIDE, depths_um=DEPTHS, uv_size=UV_SIZE, shifts_yx=SHIFTS,
                primary_depth=0.0, min_known=MIN_CERTAINTY, block_size_uv=BLOCK, rows=records,
                scope="Target classes remain unopened. Target certainty determines only evaluation eligibility.")
    write_json(WORK / "plan.json", plan)
    write_json(OUTPUT / "plan.json", plan)
    atomic(WORK / "regions.npz", lambda f: np.savez_compressed(
        f, points=np.stack([geom[1] for _, geom, _, _ in rows]),
        geometry=np.stack([geom[2] for _, geom, _, _ in rows])))
    for role in ("donor", "target"):
        idx = [i for i, (row, *_rest) in enumerate(rows) if row["role"] == role]
        values = {"index": np.asarray(idx), "known": np.stack([rows[i][2] for i in idx])}
        if role == "donor":
            values["ink"] = np.stack([rows[i][3] for i in idx])
        atomic(WORK / f"{role}_{'truth' if role == 'donor' else 'mask'}.npz",
               lambda f: np.savez_compressed(f, **values))
    read_ct(records)


def evaluation_ink():
    """Load Paris 4 ink only after the frozen predictions have been exported."""
    from paris_transfer import sha256

    required = ("scores.npz", "readouts.npz", "inference.json")
    if not all((OUTPUT / name).is_file() for name in required):
        raise FileNotFoundError("Finish the locked predictions before opening Paris 4 ink classes")
    lock = json.loads((OUTPUT / "inference.json").read_text())
    if lock["target_labels_opened"] is not False or sha256(WORK / "plan.json") != lock["data_sha256"]["plan.json"]:
        raise ValueError("Target label unsealing requires predictions from the locked plan")
    if len(lock["arms"]) != 4 or any(
        sha256(OUTPUT / (name + ".npz")) != rec["score_file_sha256"] for name, rec in lock["arms"].items()
    ):
        raise ValueError("Expected all four intact prediction archives before opening target labels")
    plan = json.loads((WORK / "plan.json").read_text())
    with np.load(WORK / "target_mask.npz", allow_pickle=False) as packed:
        idx, mask = packed["index"], packed["known"]
    marks = np.empty_like(mask)
    for spec in (s for s in SPECS if s[0] == "target"):
        resources(spec, geometry=False, label_names=("inklabels",))
        label = raw_label(spec, "inklabels")
        for j, i in enumerate(idx):
            r = plan["rows"][i]
            if spec[1] == r["cohort"]:
                marks[j] = np.asarray(label[window(*r["yx"])]) > 0
    atomic(WORK / "target_truth.npz", lambda f: np.savez_compressed(f, index=idx, known=mask, ink=marks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "ct", "evaluation-ink"))
    action = p.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "ct":
        read_ct(json.loads((WORK / "plan.json").read_text())["rows"])
    else:
        evaluation_ink()
