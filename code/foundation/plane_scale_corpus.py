"""Stage independent native CT chunks for the fixed3 scaling experiment."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from ct_cubes import DATA, Grid, rng_for, save_npz
from plane_depth_corpus import CANDIDATES, RADIUS_UM, ROOT
from plane_depth_corpus import OUT as ORIGINAL

OUT = ROOT / "data/plane_scale_corpus"
CHUNKS = 96
SITES = 8


def anchors(chunk, pitch, rng):
    margin = int(np.ceil(RADIUS_UM / pitch))
    high = np.array(chunk.shape) - margin
    if np.any(high <= margin):
        raise ValueError("Chunk does not contain the complete rotated CT field")
    anchor = rng.integers(margin, high, size=(SITES * 2, 1, 3))
    choices = np.clip(
        anchor + rng.integers(-4, 5, (SITES * 2, 24, 3)), margin, high - 1
    )
    neighborhood = np.stack(
        np.meshgrid(*([np.arange(-3, 4)] * 3), indexing="ij"), -1
    ).reshape(-1, 3)
    p = choices[:, :, None] + neighborhood

    def sample(points):
        return chunk[tuple(np.moveaxis(points, -1, 0))]

    tissue = (sample(p) > 0).mean(-1) >= 0.95
    grad = np.stack(
        [
            sample(p + delta).astype(np.float32) - sample(p - delta)
            for delta in np.eye(3, dtype=int)
        ],
        -1,
    )
    eig, vec = np.linalg.eigh(grad.swapaxes(-1, -2) @ grad)
    strength = np.where(tissue, eig[..., -1] - eig[..., -2], -1.0)
    use = np.flatnonzero((strength > 0).sum(1) >= CANDIDATES)[:SITES]
    if len(use) != SITES:
        return None
    best = np.argsort(-strength[use], axis=1, kind="stable")[:, :CANDIDATES]
    return (
        choices[use[:, None], best][..., ::-1].copy(),
        vec[use[:, None], best][..., ::-1, -1].copy(),
    )


def collect(source):
    target = OUT / source.name
    with np.load(source) as old:
        volume, pitch = str(old["volume"].item()), float(old["pitch"])
        excluded = {tuple(row) for row in old["keys"]}
    if target.exists():
        with np.load(target) as done:
            if len(done["keys"]) != CHUNKS or excluded.intersection(
                map(tuple, done["keys"])
            ):
                raise ValueError(f"Invalid existing corpus for {source.stem}")
        return
    grid = Grid(DATA / "cache" / volume / "0", volume + "/0")
    rng = rng_for("large-fixed3-separated-native-v1:" + source.stem)
    blocked = [
        np.array(row["start_zyx"])
        for row in json.loads((ROOT / "data/paris_transfer/plan.json").read_text())[
            "rows"
        ]
        if row["volume"] == volume
    ]
    high = grid.shape // grid.chunks
    keys, cuts, origins, centers, normals, shapes = [], [], [], [], [], []
    seen = set(excluded)
    for _ in range(4000):
        key = tuple(
            (rng.uniform([0.08, 0.22, 0.22], [0.92, 0.78, 0.78]) * high).astype(int)
        )
        if key in seen:
            continue
        seen.add(key)
        origin = np.array(key) * grid.chunks
        if any(
            np.all(origin < b + 120) and np.all(b < origin + grid.chunks)
            for b in blocked
        ):
            continue
        chunk = grid.chunk(key)
        if chunk is None or chunk[::4, ::4, ::4].std() < 2.0:
            continue
        result = anchors(chunk, pitch, rng)
        if result is None:
            continue
        c, n = result
        margin = int(np.ceil(RADIUS_UM / pitch))
        low = c[..., ::-1].min((0, 1)) - margin
        stop = c[..., ::-1].max((0, 1)) + margin + 1
        cut = chunk[tuple(slice(a, b) for a, b in zip(low, stop, strict=True))]
        keys.append(key)
        origins.append(origin + low)
        shapes.append(cut.shape)
        cuts.append(cut.flatten())
        centers.append(c - low[::-1])
        normals.append(n)
        if len(keys) == CHUNKS:
            break
    if len(keys) != CHUNKS:
        raise RuntimeError(f"{source.stem}: only {len(keys)} accepted")
    groups = np.repeat(np.arange(CHUNKS), SITES)
    save_npz(
        target,
        ct=np.concatenate(cuts),
        lengths=[a.size for a in cuts],
        shapes=shapes,
        origins=origins,
        keys=keys,
        chunk_ids=groups,
        groups=groups,
        centers=np.concatenate(centers).astype(np.float32),
        normals=np.concatenate(normals).astype(np.float32),
        pitch=pitch,
        volume=volume,
    )
    print(source.stem, len(keys), "fresh chunks", flush=True)


def write_coverage(files):
    counts = {
        part: {"chunks": 0, "anchors": 0, "distinct_centers": 0, "source_voxels": 0}
        for part in ("train", "validation")
    }
    for file in files:
        with np.load(OUT / file.name) as data, np.load(file) as old:
            groups, keys = data["groups"], data["keys"]
            if len(set(map(tuple, keys))) != CHUNKS or set(
                map(tuple, keys)
            ).intersection(map(tuple, old["keys"])):
                raise ValueError(f"Unexpected source overlap at {file.name}")
            c = data["centers"].astype(int)
            margin = int(np.ceil(RADIUS_UM / data["pitch"].item()))
            if np.any(c < margin) or np.any(
                c + margin >= data["shapes"][groups, None, ::-1]
            ):
                raise ValueError(
                    f"Native interpolation footprint crosses chunk boundary at {file.name}"
                )
            xyz = c + data["origins"][groups, None, ::-1]
            for part, valid in (("train", False), ("validation", True)):
                s = (groups % 6 == 0) == valid
                k = (np.arange(len(keys)) % 6 == 0) == valid
                counts[part]["chunks"] += int(k.sum())
                counts[part]["anchors"] += int(s.sum())
                counts[part]["distinct_centers"] += len(
                    np.unique(xyz[s].reshape(-1, 3), axis=0)
                )
                counts[part]["source_voxels"] += int(data["lengths"][k].sum())
    folder = ROOT / "outputs/foundation/plane_scale"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "coverage.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    files = sorted(ORIGINAL.glob("*.npz"))
    if len(files) != 35:
        raise ValueError("Expected the original 35 acquisitions")
    if args.audit_only:
        write_coverage(files)
        return
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(collect, files))
    audit = {}
    for file in files:
        with np.load(OUT / file.name) as src:
            audit[file.stem] = {
                "source_bytes": int(src["lengths"].sum()),
                "volume": src["volume"].item(),
                "train_chunks": int((np.arange(len(src["keys"])) % 6 != 0).sum()),
                "validation_chunks": int((np.arange(len(src["keys"])) % 6 == 0).sum()),
                "sites": len(src["groups"]),
                "pitch_um": float(src["pitch"]),
            }
    temp = OUT / "audit.tmp"
    temp.write_text(
        json.dumps(
            {
                "scrolls": audit,
                "old_chunk_overlap": 0,
                "split": "Group % 6 equals zero for validation; each group is a distinct native chunk.",
            },
            indent=2,
        )
        + "\n"
    )
    temp.replace(OUT / "audit.json")
    write_coverage(files)


if __name__ == "__main__":
    main()
