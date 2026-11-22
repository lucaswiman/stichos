"""Form paired wider fields from the same native CT chunks, box-averaging before decimation."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from ct_cubes import DATA, Grid, save_npz
from plane_corpus import OUT

DEST = OUT.with_name("plane_wide")


def prepare(path):
    dst = DEST / path.name
    if dst.exists():
        return
    with np.load(path) as data:
        volume = data["volume"].item()
        grid = Grid(DATA / "cache" / volume / "0")
        get = lru_cache(1)(lambda key: grid.chunk(key))
        out, pos = [], []
        for start in data["starts"]:
            key = tuple(start // grid.chunks)
            cube = get(key)
            local = np.clip(start % grid.chunks - 28, 0, grid.chunks - 112)
            crop = cube[tuple(slice(q, q + 112) for q in local)]
            reduced = crop.reshape(56, 2, 56, 2, 56, 2).mean((1, 3, 5))
            out.append(np.rint(reduced).astype("uint8"))
            pos.append(np.array(key) * grid.chunks + local)
        save_npz(
            dst,
            ct=np.stack(out),
            starts=pos,
            groups=data["groups"],
            pitch=data["pitch"] * 2,
            volume=volume,
        )


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(prepare, sorted(OUT.glob("*.npz"))))
