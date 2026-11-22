"""Collect unflattened, level-zero CT at the best available pitch near 2.4 µm per scroll."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from ct_cubes import CAT, ROOT, grid, origin, rng_for, save_npz

OUT = ROOT / "data/plane_corpus"
SIDE = 56
CHUNKS = 24


def collect(item):
    name, section = item
    path = OUT / (name + ".npz")
    if path.exists():
        return
    candidates = [
        v
        for v in section["volumes"].values()
        if origin(v) and v["properties"].get("pixel_size_um")
    ]
    if not candidates:
        raise ValueError(f"No calibrated volume for {name}")
    v = min(
        candidates,
        key=lambda v: (abs(np.log(v["properties"]["pixel_size_um"] / 2.4)), v["id"]),
    )
    g = grid(v, 0)
    pitch = v["properties"]["pixel_size_um"]
    rng = rng_for("oblique-plane-v1" + name)
    boxes = json.loads((ROOT / "data/paris_transfer/plan.json").read_text())["rows"]
    blocked = [
        np.asarray(row["start_zyx"]) for row in boxes if row["volume"] == origin(v)
    ]
    high = g.shape // g.chunks
    accepted, used, cubes, starts, groups = 0, set(), [], [], []
    for _ in range(450):
        key = tuple(
            (rng.uniform([0.08, 0.22, 0.22], [0.92, 0.78, 0.78]) * high).astype(int)
        )
        if key in used:
            continue
        used.add(key)
        base = np.array(key) * g.chunks
        if any(np.all(base < b + 120) and np.all(b < base + g.chunks) for b in blocked):
            continue
        chunk = g.chunk(key)
        if chunk is None or min(chunk.shape) < SIDE:
            continue
        group = []
        for _ in range(14):
            start = rng.integers(0, np.array(chunk.shape) - SIDE + 1)
            cube = chunk[tuple(slice(n, n + SIDE) for n in start)]
            if (cube > 0).mean() > 0.96 and cube.std() > 2:
                group.append((cube.copy(), base + start))
            if len(group) == 3:
                break
        if group:
            for cube, start in group:
                cubes.append(cube)
                starts.append(start)
                groups.append(accepted)
            accepted += 1
        if accepted == CHUNKS:
            break
    if accepted < 6:
        raise RuntimeError(f"{name} only {accepted} chunks")
    save_npz(
        path,
        ct=np.stack(cubes),
        starts=starts,
        groups=groups,
        pitch=pitch,
        volume=origin(v),
    )
    print(name, pitch, accepted, len(cubes), flush=True)


if __name__ == "__main__":
    catalog = json.loads(CAT.read_text())["samples"]
    scrolls = sorted(
        (k, v)
        for k, v in catalog.items()
        if v["sample"]["properties"].get("type") == "scroll"
    )
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(collect, scrolls))
