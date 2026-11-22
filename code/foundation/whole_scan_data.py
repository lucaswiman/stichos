"""Stage uniformly drawn native CT neighborhoods from every selected acquisition."""

import argparse
import itertools
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numcodecs
import numpy as np
from scipy.spatial import cKDTree

from ct_cubes import BUCKET, DATA, ROOT, rng_for, session

CACHE = ROOT / "data/whole_scan"
SIDE = 56
PER_SCAN = 48
THREAD = threading.local()


def source_cube(job):
    folder, url, meta, center = job
    shape, chunk = np.array(meta["shape"]), np.array(meta["chunks"])
    start = center - SIDE // 2
    low, high = np.maximum(start, 0), np.minimum(start + SIDE, shape)
    keys = [range(a, b + 1) for a, b in zip(low // chunk, (high - 1) // chunk)]
    out = np.zeros((SIDE,) * 3, np.uint8)
    if not hasattr(THREAD, "http"):
        THREAD.http = session()
    for key in itertools.product(*keys):
        k = meta.get("dimension_separator", ".").join(map(str, key))
        base = chunk * key
        a, b = np.maximum(low, base), np.minimum(high, base + chunk)
        z, y, x = a - base
        zz, yy, xx = b - base
        lo, hi = z * chunk[1] * chunk[2], zz * chunk[1] * chunk[2]
        codec = meta["compressor"]
        local = folder / k
        if local.is_file():
            if codec:
                slab = memoryview(numcodecs.get_codec(codec).decode(local.read_bytes())).cast("B")[lo:hi]
            else:
                with local.open("rb") as f:
                    f.seek(lo)
                    slab = f.read(hi - lo)
        else:
            headers = {} if codec else {"Range": f"bytes={lo}-{hi-1}"}
            resp = THREAD.http.get(url + "/" + k, headers=headers, timeout=45)
            if resp.status_code == 404:
                continue  # The Zarr fill value is zero.
            resp.raise_for_status()
            if codec:
                slab = memoryview(numcodecs.get_codec(codec).decode(resp.content)).cast("B")[lo:hi]
            elif resp.status_code == 206:
                assert resp.headers["Content-Range"].startswith(f"bytes {lo}-{hi-1}/")
                slab = resp.content
            else:
                slab = resp.content[lo:hi]
        cut = np.frombuffer(slab, np.uint8).reshape(zz-z, chunk[1], chunk[2])
        dst = tuple(slice(u, v) for u, v in zip(a-start, b-start))
        out[dst] = cut[:, y:yy, x:xx]
    return out


def locations(name, shape, shard):
    def generator(tag):
        return rng_for(f"whole-raw-v1/{name}/{tag}")

    valid = generator("valid").integers(shape, size=(PER_SCAN, 3))
    if shard == "valid":
        return valid
    rng = generator(shard)
    centers = rng.integers(shape, size=(PER_SCAN, 3))
    tree = cKDTree(valid)
    close = tree.query(centers, p=np.inf)[0] < SIDE
    while close.any():
        centers[close] = rng.integers(shape, size=(close.sum(), 3))
        close = tree.query(centers, p=np.inf)[0] < SIDE
    return centers


def build(folder, nshards):
    sources = []
    for p in sorted((ROOT / "data/plane_corpus").glob("*.npz")):
        with np.load(p) as old:
            source = old["volume"].item()  # Only the acquisition identifier is reused.
        local = DATA / "cache" / source / "0"
        meta = json.loads((local / ".zarray").read_text())
        assert meta["fill_value"] == 0 and meta["dtype"] == "|u1" and meta["order"] == "C"
        sources.append((p.stem, local, BUCKET + source + "/0", meta))
    assert len(sources) == 35
    with ThreadPoolExecutor(48) as pool:
        for shard in ["valid", *(f"train_{i:03d}" for i in range(nshards))]:
            dest = folder / shard
            dest.mkdir(parents=True, exist_ok=True)
            for name, local, url, meta in sources:
                path = dest / f"{name}.npz"
                if path.is_file():
                    continue
                shape = np.array(meta["shape"])
                centers = locations(url, shape, shard)
                jobs = ((local, url, meta, c) for c in centers)
                ct = np.stack(list(pool.map(source_cube, jobs)))
                with NamedTemporaryFile(dir=dest, suffix=".part", delete=False) as f:
                    np.savez_compressed(f, ct=ct, centers=centers, shape=shape, source=url)
                Path(f.name).replace(path)
            print(shard, len(sources)*PER_SCAN, "locations saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--shards", type=int, default=8)
    args = parser.parse_args()
    build(args.out, args.shards)
