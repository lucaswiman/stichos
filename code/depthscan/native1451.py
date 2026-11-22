"""Matched, frozen Hecate 2.4 µm pilot on three released PHerc. 1451 surfaces."""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WORK = DATA / "native1451"
OUT = ROOT / "outputs" / "depthscan"
HECATE = ROOT / "models" / "native1451_hecate"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_lib
import ds_vol

UNITS = ("w1451_11", "t3h_00", "t3yb_12")
CONTROL = "pherc0841"
FRAME = 1024
PAD = 32
RATIO = 4
TILE = 512
PITCH = 2.4
CENTER_PLANES = {
    CONTROL: (0, 12, -12),
    "w1451_11": (2, -10, 14),
    "t3h_00": (-2, -14, 10),
    "t3yb_12": (-2, -14, 10),
}
SCAN = {
    CONTROL: ("PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr",
              (15121, 30469, 30469), 2.403),
    "target": ("PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked.zarr",
               (59944, 20811, 20811), 2.399),
}


def control_labels():
    path = DATA / "pherc0841_w00"
    ink = np.load(path / "lab96.npy", mmap_mode="r") > 0.5
    mask = np.load(path / "mask96.npy", mmap_mode="r")
    official = np.asarray(zarr.open(str(path / "labels" / "validation.zarr" / "2"), mode="r"))
    # Follow the same transferred-label index scale as lab96.npy and mask96.npy.
    rows, cols = [(np.arange(n) * (length / n)).astype(int)
                  for n, length in zip(ink.shape, official.shape)]
    return ink, mask & (official[np.ix_(rows, cols)] > 0)


def save_plan():
    if (OUT / "native1451_protocol.json").exists():
        raise FileExistsError("Use the existing pre-specified native1451_protocol.json")
    plan = {}
    for unit in (CONTROL, *UNITS):
        if unit == CONTROL:
            ink, mask = control_labels()
            valid = np.load(DATA / "pherc0841_w00" / "valid96.npy", mmap_mode="r")
            priority = ink & mask & valid
        else:
            valid = np.load(DATA / "pherc1451_scan" / f"{unit}_valid.npy", mmap_mode="r")
            priority = valid
        centroid = [float(np.dot(np.arange(valid.shape[axis]), valid.sum(axis=1 - axis)) /
                          valid.sum()) for axis in (0, 1)]
        rows = []
        for y in range(PAD, valid.shape[0] - FRAME - PAD + 1, 128):
            for x in range(PAD, valid.shape[1] - FRAME - PAD + 1, 128):
                crop = np.s_[y:y + FRAME, x:x + FRAME]
                if valid[crop].mean() < 0.99:
                    continue
                dist = (y + FRAME / 2 - centroid[0])**2 + (x + FRAME / 2 - centroid[1])**2
                rows.append((int(priority[crop].sum()), -dist, -y, -x))
        count, _, y, x = max(rows)
        plan[unit] = dict(y=-y, x=-x, coarse_size=FRAME, coarse_guard=PAD,
                          centers_um=[round(v * PITCH, 4) for v in CENTER_PLANES[unit]],
                          selection_count=count, coarse_valid_centroid=centroid)
    (OUT / "native1451_protocol.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2), flush=True)


def load_mesh(unit):
    if unit == CONTROL:
        path = DATA / "pherc0841_mesh" / "w00_fine_t2"
    else:
        path, = (DATA / "pherc1451_surfaces_v3" / "pherc1451_surfaces_v3" / "surfaces" / "gated").glob(
            f"{unit}-on-*.tifxyz")
    xyz = np.stack([tifffile.imread(path / f"{axis}.tif") for axis in "xyz"], axis=-1)
    valid = (xyz[..., 0] > 0) & (xyz[..., 2] > 8) if unit == CONTROL else xyz[..., 0] != -1
    normals = ds_lib.normals(xyz, valid, sigma=1.0)
    return xyz, normals, valid


def bilinear(arr, rows, cols):
    """Interpolate with continuous UV coordinates instead of quantized CV2 weights."""
    r = np.floor(rows).astype(int)
    c = np.floor(cols).astype(int)
    wr = (rows - r).astype(np.float32)
    wc = (cols - c).astype(np.float32)
    if not (r.min() >= 0 and r.max() + 1 < arr.shape[0] and
            c.min() >= 0 and c.max() + 1 < arr.shape[1]):
        raise ValueError("Pilot crop extends beyond the mesh")
    if arr.ndim == 3:
        wr, wc = wr[..., None], wc[..., None]
    a = arr[r, c] * (1 - wc) + arr[r, c + 1] * wc
    b = arr[r + 1, c] * (1 - wc) + arr[r + 1, c + 1] * wc
    return a * (1 - wr) + b * wr


def chunk_keys(points, normals, valid, offsets, shape, size):
    """Conservative per-block envelopes for the needed attenuation cells."""
    keys = set()
    chunks = np.ceil(np.asarray(shape) / size).astype(int)
    for y in range(0, points.shape[0], 64):
        for x in range(0, points.shape[1], 64):
            crop = np.s_[y:y + 64, x:x + 64]
            active = valid[crop]
            if not active.any():
                continue
            ends = points[crop][active] + offsets[[0, -1], None, None] * normals[crop][active]
            lo = np.floor(ends.min(axis=(0, 1))).astype(int)[::-1]
            hi = np.floor(ends.max(axis=(0, 1))).astype(int)[::-1] + 1
            start, stop = np.maximum(lo // size, 0), np.minimum(hi // size + 1, chunks)
            keys.update(product(*(range(a, b) for a, b in zip(start, stop))))
    return keys


def tight_box(volume, keys):
    """Assemble only cached chunks intersecting any sub-block's envelope."""
    coords = np.asarray(list(keys))
    low = coords.min(axis=0)
    high = coords.max(axis=0) + 1
    size = volume.C
    result = np.zeros((high - low) * size, dtype=np.uint8)
    for key in coords:
        path = Path(volume.cache).joinpath(*(str(v) for v in key))
        if path.exists():
            offset = (key - low) * size
            result[tuple(slice(a, a + size) for a in offset)] = np.fromfile(
                path, dtype=np.uint8).reshape(size, size, size)
        elif not Path(str(path) + ".404").exists():
            raise OSError(f"Failed to retrieve {path.relative_to(volume.cache)}")
    return result, low * size


def sample_tile(volume, points, normals, active, offsets, keys):
    p, n = points[active], normals[active]
    if keys is None:
        ends = p + offsets[[0, -1], None, None] * n
        lo = np.floor(ends.min(axis=(0, 1))).astype(int)[::-1]
        hi = np.floor(ends.max(axis=(0, 1))).astype(int)[::-1] + 2
        box, org = volume.box(lo, hi)
    else:
        box, org = tight_box(volume, keys)
    p = p[:, ::-1] - org.astype(np.float32)
    n = n[:, ::-1]
    block = np.zeros((len(offsets), *active.shape), dtype=np.uint8)
    for i in range(0, len(offsets), 8):
        coords = p[None] + offsets[i:i + 8, None, None] * n[None]
        block[i:i + 8, active] = map_coordinates(
            box, coords.transpose(2, 0, 1), order=1, mode="grid-constant",
            cval=0, prefilter=False)
    return block, active & block.any(axis=0)


def render(unit, plan, first_only=False, tight=True, resume_row=0):
    crop = plan[unit]
    root = WORK / unit
    root.mkdir(parents=True, exist_ok=True)
    mode = "center" if first_only else "full"
    slab = root / f"{mode}_ct.npy"
    if slab.exists():
        return
    coarse_origin = np.array([crop["y"], crop["x"]]) - PAD
    width = (FRAME + PAD * 2) * RATIO
    xyz, normals, valid = load_mesh(unit)
    path, shape, voxel_um = SCAN[CONTROL if unit == CONTROL else "target"]
    volume = ds_vol.Vol(ds_vol.BKT + path + "/0/", shape, 128, str(WORK / path.split("/")[0] / "0"))
    shifts = CENTER_PLANES[unit][:1] if first_only else CENTER_PLANES[unit]
    low, high = min(shifts) - 32, max(shifts) + 32
    offsets = ((np.arange(low, high, dtype=np.float32) + 0.5) * (PITCH / voxel_um))
    mask = np.zeros((width, width), dtype=bool)
    tmp = slab.with_suffix(".npy.part")
    expected = (len(offsets), width, width)
    if resume_row:
        values = np.lib.format.open_memmap(tmp, mode="r+")
        if values.shape != expected or values.dtype != np.uint8 or not 0 < resume_row < width:
            raise ValueError("Cannot resume the requested partial slab")
        for y in range(0, resume_row, TILE):
            mask[y:y + TILE] = values[:, y:min(y + TILE, resume_row)].any(axis=0)
    else:
        values = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=expected)
    start = time.monotonic()
    with ThreadPoolExecutor(40) as network, ThreadPoolExecutor(4) as cpu:
        for y in range(resume_row, width, TILE):
            tiles = []
            for x in range(0, width, TILE):
                y1, x1 = min(y + TILE, width), min(x + TILE, width)
                rs = coarse_origin[0] + np.arange(y, y1) / RATIO
                cs = coarse_origin[1] + np.arange(x, x1) / RATIO
                if unit == CONTROL:
                    rs, cs = [((uv + 0.5) * 9.6 / 9.366 - 0.5) * 0.05 for uv in (rs, cs)]
                else:
                    rs, cs = [uv / 20 for uv in (rs, cs)]
                rows, cols = np.ix_(rs, cs)
                active = bilinear(valid, rows, cols) > 0.999
                if not active.any():
                    continue
                points = bilinear(xyz, rows, cols)
                ns = bilinear(normals, rows, cols)
                ns /= np.maximum(np.linalg.norm(ns, axis=-1, keepdims=True), 1e-9)
                keys = chunk_keys(points, ns, active, offsets, shape, volume.C) if tight else None
                tiles.append((x, x1, points, ns, active, keys))
            if tight and tiles:
                keys = set.union(*(tile[-1] for tile in tiles))
                list(network.map(volume._get, ("/".join(map(str, key)) for key in keys)))
            executor = cpu.map if tight else map
            args = [(volume, points, ns, active, offsets, keys)
                    for _, _, points, ns, active, keys in tiles]
            for (x, x1, *_), (block, valid_block) in zip(
                    tiles, executor(lambda args: sample_tile(*args), args), strict=True):
                values[:, y:y1, x:x1] = block
                mask[y:y1, x:x1] = valid_block
            print(f"{unit} {mode}: rendered rows {min(y + TILE, width)}/{width}, "
                  f"{volume.fetched} chunks in {time.monotonic() - start:.1f}s", flush=True)
    values.flush()
    del values
    common = mask[PAD * RATIO:(PAD + FRAME) * RATIO:RATIO,
                  PAD * RATIO:(PAD + FRAME) * RATIO:RATIO]
    if common.mean() < 0.90:
        raise RuntimeError(f"{unit} valid level-0 CT fraction {common.mean():.3f}")
    np.save(root / f"{mode}_valid96.npy", common)
    tmp.rename(slab)


def infer(unit, first_only=False, batch_size=2, channels_last=False):
    import torch

    sys.path.insert(0, str(HECATE))
    import hecate

    torch.set_num_threads(4)
    root = WORK / unit
    mode = "full" if (root / "full_ct.npy").exists() or not first_only else "center"
    source = np.load(root / f"{mode}_ct.npy", mmap_mode="r", allow_pickle=False)
    shifts = CENTER_PLANES[unit][:1] if first_only else CENTER_PLANES[unit]
    low = min(CENTER_PLANES[unit] if mode == "full" else shifts) - 32
    model = None
    for center in shifts:
        window = source[center - 32 - low:center + 32 - low]
        for order in ("up", "down"):
            path = root / f"hecate_{center:+d}_{order}.npy"
            if path.exists():
                continue
            if model is None:
                model = hecate.load_model(HECATE / "hecate_2.4um.pth", "cuda")
                if channels_last:
                    torch.nn.utils.convert_conv3d_weight_memory_format(model, torch.channels_last_3d)
            begin = time.monotonic()
            print(f"{unit} center {center * PITCH:+.1f} µm {order}", flush=True)
            native = np.empty(source.shape[1:], dtype=np.uint8)
            hecate.predict(model, window, native, reverse=(order == "down"),
                           batch_size=batch_size, precision="bf16")
            # Pool around coarse sample centers, whose indices are multiples of four.
            i = PAD * RATIO - 1
            size = FRAME * RATIO
            native = native[i:i + size, i:i + size]
            coarse = native.reshape(FRAME, RATIO, FRAME, RATIO).mean((1, 3))
            np.save(root / f"hecate_native_{center:+d}_{order}.npy", native)
            temp = path.with_name(path.stem + ".part.npy")
            np.save(temp, (coarse / 255).astype(np.float32))
            temp.rename(path)
            print(f"{unit} completed {center * PITCH:+.1f} µm {order} in "
                  f"{time.monotonic() - begin:.1f}s", flush=True)


def benchmark(unit, batch_size):
    import torch

    sys.path.insert(0, str(HECATE))
    import hecate

    torch.set_num_threads(4)
    root = WORK / unit
    source_path = root / "full_ct.npy"
    if not source_path.exists():
        source_path = root / "full_ct.npy.part"
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    offset = CENTER_PLANES[unit][0] - min(CENTER_PLANES[unit])
    window = source[offset:offset + 64, 128:640, 128:640]
    if (window.mean() < 15):
        raise RuntimeError("Benchmark tile has no usable CT")
    model = hecate.load_model(HECATE / "hecate_2.4um.pth", "cuda")
    output = np.empty((512, 512), dtype=np.uint8)
    reference = None
    for layout, width in (("NCDHW", batch_size), ("NDHWC", batch_size), ("NDHWC", 4)):
        if layout == "NDHWC":
            torch.nn.utils.convert_conv3d_weight_memory_format(model, torch.channels_last_3d)
        for run in range(2):
            begin = time.monotonic()
            hecate.predict(model, window, output, batch_size=width, precision="bf16")
            print(f"benchmark {layout} run {run+1}: 9 tiles in {time.monotonic() - begin:.3f}s "
                  f"(batch size {width}, output mean {output.mean():.3f})", flush=True)
        if reference is None:
            reference = output.copy()
        other = output.astype(np.int16) - reference
        print(f"{layout} batch {width}: compared with original format: "
              f"MAE={np.abs(other).mean():.4g} of 255, "
              f"max error={np.abs(other).max()} of 255, "
              f"r={np.corrcoef(output.ravel(), reference.ravel())[0, 1]:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "render", "infer", "benchmark"))
    parser.add_argument("units", nargs="*", choices=(CONTROL, *UNITS))
    parser.add_argument("--first-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--dense-chunks", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--resume-row", type=int, default=0)
    args = parser.parse_intermixed_args()
    if args.stage == "plan":
        save_plan()
    elif args.stage == "render":
        plan = json.loads((OUT / "native1451_protocol.json").read_text())
        for unit in args.units:
            render(unit, plan, args.first_only, tight=not args.dense_chunks,
                   resume_row=args.resume_row)
    elif args.stage == "infer":
        for unit in args.units:
            infer(unit, args.first_only, args.batch_size, args.channels_last)
    else:
        benchmark(args.units[0], args.batch_size)


if __name__ == "__main__":
    main()
