"""Prepare fixed, geometrically separated CT pools and whole-donor-segment splits."""
import hashlib
import itertools
import json
from pathlib import Path
import tempfile

import numpy as np
import tifffile


ROOT = Path(__file__).resolve().parents[2]
FOUNDATION = ROOT / "outputs/foundation"
OUT = FOUNDATION / "seen_scroll_data"
DATA = ROOT / "data"
BACKUP = DATA / "studio-training-data/backup_extracted/remote"
CAMPAIGN = BACKUP / "home/ubuntu/donor-spirals-20260921"
SIZE, GOAL, BUFFER = 128, 192, 256
WORLD_MARGIN_UM = 100.
SEED, DONOR_SEED = 52121, 140847
TARGET = {
    "PHerc0841": {
        "pherc0841_w00": (DATA / "pherc0841_mesh/w00_tr", 9.366),
    },
    "PHerc1447": {
        f"pherc1447_ymn_{w}": (DATA / "pherc1447_mesh" / f"{w}_flat", 8.64)
        for w in ("w058", "w060")
    },
}


def read(path):
    return json.loads(path.read_text())


def array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def coordinates(rows):
    return np.asarray([(r["y"], r["x"]) for r in rows], dtype=np.float64).reshape(-1, 2)


def rectangle_distances(a, b):
    gap = np.maximum(np.abs(a[:, None] - b[None]) - SIZE, 0)
    return np.linalg.norm(gap, axis=-1)


def box_distances(a, b):
    gap = np.maximum(a[:, None, 0] - b[None, :, 1], b[None, :, 0] - a[:, None, 1])
    return np.linalg.norm(np.maximum(gap, 0), axis=-1)


def candidates(segment):
    valid = array(DATA / segment / "valid96.npy")
    height, width = valid.shape
    if array(DATA / segment / "ct96.npy").shape != (height, width, 16):
        raise ValueError(f"Unexpected surface stack dimensions for {segment}")
    return np.asarray([
        (y, x) for y in range(0, height - SIZE + 1, SIZE) for x in range(0, width - SIZE + 1, SIZE)
        if np.mean(valid[y:y + SIZE:8, x:x + SIZE:8]) >= .99
    ], dtype=int)


class Geometry:
    def __init__(self, path, pitch, target, offset=(0, 0)):
        self.path, self.pitch = path, pitch
        meta = read(path / "meta.json")
        self.scale = np.asarray(meta["scale"][::-1], dtype=float)
        self.offset = np.asarray(offset, dtype=float)
        self.ratio = 9.6 / pitch if target else 1
        self.center_offset = (self.ratio - 1) / 2 if target else 0
        self.xyz = np.stack([tifffile.imread(path / f"{dim}.tif") for dim in "xyz"], axis=-1)

    def boxes(self, xy):
        # Enclose every chart vertex which can interpolate into the full crop, plus
        # one input-plane pixel for source resizing. Bounding the normal direction
        # independently on each axis also covers off-axis CT interpolation.
        lo = np.floor(((xy + self.offset - 1) * self.ratio + self.center_offset) * self.scale).astype(int)
        hi = np.ceil(((xy + self.offset + SIZE) * self.ratio + self.center_offset) * self.scale).astype(int) + 1
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, self.xyz.shape[:2])
        boxes = []
        for (y0, x0), (y1, x1) in zip(lo, hi):
            xyz = self.xyz[y0:y1, x0:x1]
            valid = xyz[np.isfinite(xyz).all(-1) & (xyz > 0).all(-1)]
            if not len(valid):
                raise ValueError(f"Chart contains no registered vertices at {y0}, {x0} in {self.path}")
            boxes.append([valid.min(0)*self.pitch, valid.max(0)*self.pitch])
        return np.asarray(boxes, dtype=np.float64) + np.array([-1, 1])[None, :, None] * WORLD_MARGIN_UM


def row(object_name, segment, xy):
    return dict(object=object_name, segment=segment, y=int(xy[0]), x=int(xy[1]), size=SIZE)


def target_pool(object_name, eval_rows, rng):
    charts = TARGET[object_name]
    meshes = {s: Geometry(path, pitch, target=True) for s, (path, pitch) in charts.items()}
    footprint = {s: coordinates([r for r in eval_rows if r["segment"] == s]) for s in charts}
    eval_boxes = {s: meshes[s].boxes(q) for s, q in footprint.items()}
    selected, details = [], {}
    per_chart = GOAL // len(charts)
    for s, geometry in meshes.items():
        eligible = candidates(s)
        chart_distance = rectangle_distances(eligible, footprint[s]).min(1)
        valid = eligible[chart_distance >= BUFFER]
        world = geometry.boxes(valid)
        world_distance = {t: box_distances(world, b).min(1) for t, b in eval_boxes.items()}
        keep = np.flatnonzero(np.min(np.stack(list(world_distance.values())), axis=0) > 0)
        print(object_name, s, "chart-disjoint", len(valid), "world-disjoint", len(keep), flush=True)
        if len(keep) < per_chart:
            raise ValueError(f"{s} has only {len(keep)} audited CT contexts for planned {per_chart}; no pools published")
        take = rng.permutation(keep)[:per_chart]
        selected.extend(row(object_name, s, p) for p in valid[take])
        details[s] = dict(
            valid_grid=len(eligible), chart_disjoint=len(valid), world_disjoint=len(keep), selected=len(take),
            min_rectangle_gap_px=float(rectangle_distances(valid[take], footprint[s]).min()),
            min_padded_world_box_gap_um_by_eval_chart={k: float(v[take].min()) for k, v in world_distance.items()},
        )
    return selected, details


def reference_pools(original, validation, rng):
    charts = sorted({(r["object"], r["segment"]) for r in original})
    available = {}
    for obj, segment in charts:
        q = candidates(segment)
        blocked = coordinates([r for r in original + validation if r["segment"] == segment])
        keep = rectangle_distances(q, blocked).min(1) > 0
        # Edge-touching 128-grid crops do not intersect the half-open pixel footprint.
        if np.all(blocked % SIZE == 0):
            used = set(map(tuple, blocked))
            keep = np.asarray([tuple(r) not in used for r in q])
        available[obj] = q[keep]
    quota = {obj: min(GOAL // len(charts), len(available[obj]) // 2) for obj, _ in charts}
    while sum(quota.values()) < GOAL:
        expandable = [obj for obj, _ in charts if quota[obj] < len(available[obj]) // 2]
        if not expandable:
            raise ValueError("Insufficient disjoint reference capacity for two matched slots")
        obj = min(expandable, key=lambda name: (quota[name], name))
        quota[obj] += 1
    pools = [[], []]
    for obj, segment in charts:
        n = quota[obj]
        chosen = rng.permutation(len(available[obj]))[:2*n]
        for i, ids in enumerate((chosen[:n], chosen[n:])):
            pools[i].extend(row(obj, segment, p) for p in available[obj][ids])
    for i, pool in enumerate(pools):
        for obj, segment in charts:
            a = coordinates([r for r in pool if r["segment"] == segment])
            b = coordinates([r for r in original + validation + pools[1-i] if r["segment"] == segment])
            overlap = (np.abs(a[:, None] - b[None]) < SIZE).all(-1)
            if overlap.any():
                raise ValueError("Reference crop intersects an existing SSL or validation crop")
    return pools, {k: dict(available=len(available[k]), per_pool=v) for k, v in quota.items()}


def donor_split(rows):
    rng = np.random.default_rng(DONOR_SEED)
    calibration, details = [], {}
    for obj, dirname in (("PHerc0814", "814"), ("PHerc0009B", "9B")):
        root = CAMPAIGN / dirname
        pitch = read(root / "config/scan.json")["voxel_size_um"]
        groups = {s: [i for i, r in enumerate(rows) if r["segment"] == s]
                  for s in sorted({r["segment"] for r in rows if r["object"] == obj})}
        if len(groups) != 10:
            raise ValueError(f"Unexpected count of donor charts for {obj}")
        boxes, mesh_paths = {}, {}
        for s, ids in groups.items():
            m = read(root / "full-canvases" / s / "mapping.json")
            path = BACKUP / m["mesh"].lstrip("/")
            ox, oy = m["crop_xyxy"][:2]
            geometry = Geometry(path, pitch, target=False, offset=(oy, ox))
            boxes[s] = geometry.boxes(coordinates([rows[i] for i in ids]))
            mesh_paths[s] = str(path.relative_to(ROOT))
        if len(set(mesh_paths.values())) != len(groups):
            raise ValueError(f"Multiple donor charts use an identical mesh for {obj}")
        separation = {
            (a, b): float(box_distances(boxes[a], boxes[b]).min())
            for a, b in itertools.combinations(groups, 2)
        }
        def minimum(held):
            return min(separation[tuple(sorted((a, b)))] for a in held for b in groups if b not in held)
        options = list(itertools.combinations(groups, 2))
        available = [options[i] for i in rng.permutation(len(options)) if minimum(options[i]) > 0]
        print("Donor physical split", obj, len(available), "eligible of", len(options), flush=True)
        if not available:
            raise ValueError(f"No choice of two calibration segments is separated from adaptation CT for {obj}")
        held = available[0]
        calibration.extend(i for s in held for i in groups[s])
        details[obj] = dict(calibration_segments=list(held), adaptation_segments=[s for s in groups if s not in held],
                            geometry_separated_pairs=len(available), total_pairs=len(options),
                            min_padded_world_box_gap_um=minimum(held), meshes=mesh_paths)
    calibration = sorted(calibration)
    adaptation = sorted(set(range(len(rows))) - set(calibration))

    # Donor labels are opened only after all IDs have been chosen from geometry.
    lab = array(FOUNDATION / "train_label.npy")
    for obj, rec in details.items():
        rec["mask_pixels"] = {}
        for arm, ids in (("adaptation", adaptation), ("calibration", calibration)):
            select = [i for i in ids if rows[i]["object"] == obj]
            counts = np.bincount(lab[select].ravel(), minlength=3)
            if not counts[1:3].all():
                raise ValueError(f"Missing one donor label class in {obj} {arm}")
            rec["mask_pixels"][arm] = dict(background=int(counts[1]), ink=int(counts[2]), crops=len(select))
    return adaptation, calibration, details


def save_stack(dest, rows):
    values = np.empty((len(rows), SIZE, SIZE, 16), dtype=np.uint8)
    sources = {s: array(DATA / s / "ct96.npy") for s in {r["segment"] for r in rows}}
    for i, r in enumerate(rows):
        y, x = r["y"], r["x"]
        values[i] = sources[r["segment"]][y:y+SIZE, x:x+SIZE]
    np.save(dest, values)


def main():
    manifest_path = FOUNDATION / "manifest.json"
    manifest = read(manifest_path)
    validation = read(FOUNDATION / "surface_val_coords.json")
    rng = np.random.default_rng(SEED)
    pools, audits = {}, {}
    for obj in TARGET:
        pools["target" + obj[-4:]], audits[obj] = target_pool(obj, manifest["eval"], rng)
    refs, reference_audit = reference_pools(manifest["ssl"], validation, rng)
    pools["reference0841"], pools["reference1447"] = refs
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        for slot, rows in pools.items():
            if len(rows) != GOAL:
                raise ValueError(f"Incorrect sample count for {slot}")
            save_stack(folder / (slot + ".npy"), rows)
            (folder / (slot + ".npy")).replace(OUT / (slot + ".npy"))
        print(f"Published four {GOAL}-crop NHWD pools", flush=True)
        adapt, cal, donor_audit = donor_split(manifest["train"])
        result = dict(
            manifest_sha256=digest(manifest_path), source_seed=SEED, donor_seed=DONOR_SEED,
            reference_audit=reference_audit, target_audit=audits, donor_audit=donor_audit,
            adapt_indices=adapt, calibration_indices=cal, crops_per_extra_slot=GOAL,
            source_selection_inputs=["ct96.npy", "valid96.npy", "tifxyz surface meshes",
                                     "preexisting manifest SSL and evaluation crop coordinates",
                                     "preexisting SSL validation coordinates"],
            chart_guard_pixels=BUFFER, world_box_padding_each_axis_um=WORLD_MARGIN_UM,
            limitations=("World check bounds all mesh vertices contributing to each full surface-render crop and "
                         "adds a 100 µm envelope in each world direction for the 16 depth planes and interpolation. "
                         "It uses the existing surface-to-CT registration and is conditional on its fidelity. "
                         "Reference crops share the original source charts and are checked for 2D rectangle "
                         "intersections. Donor checks use expanded world boxes of the manifest CT crops."),
            pools={k: dict(path=k + ".npy", coordinates=v, sha256=digest(OUT / (k + ".npy")))
                   for k, v in pools.items()},
        )
        (folder / "data.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        (folder / "data.json").replace(OUT / "data.json")
        print("Split sizes", len(adapt), len(cal), "audited donor crops", flush=True)


if __name__ == "__main__":
    main()
