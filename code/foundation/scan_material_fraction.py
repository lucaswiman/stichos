"""Estimate native-voxel material occupancy by stratified sampling of the full scan grids."""

import itertools
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from skimage.filters import threshold_otsu

from ct_cubes import BUCKET, DATA, ROOT, rng_for, save_npz, session

STRATA = 6
DRAWS = 2
CACHE = ROOT / "data/scan_material_fraction"
OUT = ROOT / "outputs/foundation/scan_material_fraction.json"
THREAD = threading.local()


def row_histogram(job):
    folder, url, meta, z, y, x, xmin, xmax = job
    dz, dy, dx = meta["chunks"]
    key = meta.get("dimension_separator", ".").join(map(str, (z // dz, y // dy, x // dx)))
    lo = (z % dz * dy + y % dy) * dx + max(0, xmin - x // dx * dx)
    hi = (z % dz * dy + y % dy) * dx + min(dx, xmax - x // dx * dx)
    path = folder / key
    codec = meta["compressor"]
    if path.is_file():
        if codec:
            raw = memoryview(numcodecs.get_codec(codec).decode(path.read_bytes())).cast("B")[lo:hi]
        else:
            with path.open("rb") as stream:
                stream.seek(lo)
                raw = stream.read(hi - lo)
    else:
        if not hasattr(THREAD, "http"):
            THREAD.http = session()
        headers = {} if codec else {"Range": f"bytes={lo}-{hi-1}"}
        response = THREAD.http.get(url + "/" + key, headers=headers, timeout=35)
        if response.status_code == 404:
            raw = bytes(hi - lo)
        else:
            response.raise_for_status()
            if codec:
                raw = memoryview(numcodecs.get_codec(codec).decode(response.content)).cast("B")[lo:hi]
            elif response.status_code == 206:
                assert response.headers["Content-Range"].startswith(f"bytes {lo}-{hi-1}/")
                raw = response.content
            else:
                raw = response.content[lo:hi]
    assert len(raw) == hi - lo > 0
    return np.bincount(np.frombuffer(raw, np.uint8), minlength=256).astype(np.uint16)


def draw(p, pool):
    with np.load(p) as d:
        origin = str(d["volume"].item())
        pitch = d["pitch"].item()
    folder = DATA / "cache" / origin / "0"
    meta = json.loads((folder / ".zarray").read_text())
    assert meta["fill_value"] == 0 and meta["dtype"] == "|u1" and meta["order"] == "C"
    bounds = [np.linspace(0, n, STRATA + 1, dtype=int) for n in meta["shape"]]
    rng = rng_for("native-volume-fraction-v1" + origin)
    weights, jobs = [], []
    for iz, iy, ix in itertools.product(range(STRATA), repeat=3):
        low, high = np.array([(b[i], b[i+1]) for b, i in zip(bounds, (iz, iy, ix))]).T
        weights.append(np.prod(high - low))
        for _ in range(DRAWS):
            z, y, x = rng.integers(low, high)
            jobs.append((folder, BUCKET + origin + "/0", meta, z, y, x, low[2], high[2]))
    dest = CACHE / p.name
    if not dest.exists():
        hist = np.stack(list(pool.map(row_histogram, jobs))).reshape(-1, DRAWS, 256)
        save_npz(dest, hist=hist, weights=weights, points=np.array([j[3:6] for j in jobs]),
                 shape=meta["shape"], pitch=pitch, origin=origin)
    with np.load(dest) as d:
        assert d["origin"].item() == origin
        hist = d["hist"]
    weight = np.array(weights, float) / np.sum(weights)
    # A uniform x selects each clipped row segment with probability proportional to its length.
    # Averaging its intensities at fixed y,z reduces noise without changing its design weight.
    ray = hist / hist.sum(2, keepdims=True)
    h = weight @ ray.mean(1)
    t = int(threshold_otsu(hist=(h[1:], np.arange(1, 256))))
    support = 1 - h[0]
    material = h[t+1:].sum()
    # Two independent draws per stratum give a design-based SE conditional on the threshold.
    se = np.sqrt(np.sum(weight**2 * ray[:, :, t+1:].sum(2).var(1, ddof=1) / DRAWS))
    smoothed = gaussian_filter1d(h[1:], 3)
    peaks = (1 + find_peaks(smoothed, prominence=smoothed.max() * 0.035, distance=8)[0]).tolist()
    lower = [v for v in peaks if v < t]
    upper = [v for v in peaks if v > t]
    valley = None
    if lower and upper:
        a, b = lower[-1], upper[0]
        valley = a + int(np.argmin(smoothed[a-1:b]))
    cutoff = t if valley is None else valley
    return dict(
        source=origin, voxels=int(np.prod(meta["shape"])), pitch_um=pitch,
        threshold=t, nonzero=support, material=material, se=se, peaks=peaks,
        valley_threshold=valley, valley_or_otsu_material=h[cutoff+1:].sum(),
        rays=len(jobs), lower_threshold_fraction=h[max(1, t-10)+1:].sum(),
        higher_threshold_fraction=h[min(255, t+10)+1:].sum(),
    )


def summarize(rows, weights):
    w = np.array(weights, float)
    w /= w.sum()
    keys = ("material", "nonzero", "valley_or_otsu_material", "lower_threshold_fraction", "higher_threshold_fraction")
    summary = {k: float(w @ [r[k] for r in rows]) for k in keys}
    summary["material_of_nonzero"] = summary["material"] / summary["nonzero"]
    summary["valley_or_otsu_of_nonzero"] = summary["valley_or_otsu_material"] / summary["nonzero"]
    summary["conditional_sampling_se"] = float(np.linalg.norm(w * [r["se"] for r in rows]))
    return summary


if __name__ == "__main__":
    rows = {}
    with ThreadPoolExecutor(48) as pool:
        for p in sorted((ROOT / "data/plane_corpus").glob("*.npz")):
            rows[p.stem] = draw(p, pool)
            r = rows[p.stem]
            print(p.stem, round(r["nonzero"], 3), round(r["material"], 3), r["threshold"], r["peaks"], flush=True)
    assert len(rows) == 35
    records = list(rows.values())
    result = dict(strata_per_axis=STRATA, draws_per_stratum=DRAWS, scans=rows,
                  voxel_weighted=summarize(records, [r["voxels"] for r in records]),
                  physical_volume_weighted=summarize(records, [r["voxels"]*r["pitch_um"]**3 for r in records]),
                  equal_scan=summarize(records, np.ones(len(records))))
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["voxel_weighted"], result["physical_volume_weighted"], flush=True)
