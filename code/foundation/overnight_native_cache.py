"""Store exact frozen PS8 prefix states for the donor-only overnight experiment."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from paris_transfer import CUBE, SHAPE, measured_input, sample_batch
from train_cubes import write_json


SUFFIXES = (1, 2, 4, 8)
MAX_CACHE_GIB = 26


def rotate(raw, points, k):
    """Rotate the world CT lattice and its actual query coordinates together."""
    raw = np.rot90(raw, k, axes=(-2, -1))
    out = points.copy()
    for _ in range(k):
        yy = CUBE - 1 - out[..., 2]
        out[..., 2] = out[..., 1]
        out[..., 1] = yy
    return raw, out


def make_grid(points, device):
    return torch.from_numpy(2 * (points[..., ::-1].copy() + .5) / CUBE - 1).to(device)


def context(model):
    return dict(rope=model._get_rot_pos_embed(SHAPE), rope_shape=SHAPE,
                rope_coords=model._get_shared_per_block_rope_coords(SHAPE))


def sample(model, normalized, grid):
    feature = F.normalize(normalized[:, model.num_prefix_tokens:].float(), dim=-1)
    feature = feature.reshape(len(normalized), *SHAPE, 864).permute(0, 4, 1, 2, 3).contiguous()
    return F.grid_sample(feature, grid, mode="bilinear", padding_mode="border",
                         align_corners=False).permute(0, 2, 3, 4, 1)


def forward_suffix(model, hidden, grid, last, kwargs):
    for block in model.blocks[-last:]:
        hidden = block(hidden, **kwargs)
    return sample(model, model.norm(hidden), grid)


@contextmanager
def _exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
        fcntl.flock(handle, fcntl.LOCK_UN)


@torch.inference_mode()
def _serialize(folder, stamp, model, raw_ct, points, entries, device, suffixes):
    info_path = folder / "ready.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text())
        if info["identity"] != stamp:
            raise ValueError(f"Stale frozen cache at {folder}")
        for record in info["arrays"].values():
            path = folder / record["file"]
            if not path.is_file() or path.stat().st_size != record["file_bytes"]:
                raise ValueError(f"Missing or incomplete frozen cache array at {path}")
        return info

    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    kwargs = context(model)
    cuts = {len(model.blocks) - n: n for n in suffixes}
    if len(model.blocks) != 24:
        raise ValueError("Expected 24 official PS8 blocks")
    n = len(entries)
    feature_shape = (n, 3, 12, 12, 864)
    states_shape = (n, int(np.prod(SHAPE)) + model.num_prefix_tokens, 864)
    est = (np.prod(feature_shape) + len(cuts) * np.prod(states_shape)) * 4
    if est > MAX_CACHE_GIB * 1024**3:
        raise ValueError(f"Requested prefix cache {est / 1024**3:.1f} GiB exceeds cap")
    arrays = {0: np.lib.format.open_memmap(folder / "last0.part.npy", mode="w+", dtype=np.float32,
                                         shape=feature_shape)}
    dtype = {0: "float32"}
    for last in suffixes:
        arrays[last] = np.lib.format.open_memmap(folder / f"last{last}.part.npy", mode="w+",
                                               dtype=np.float32, shape=states_shape)
    query_all = np.empty((n, 3, 12, 12, 3), np.float32)
    t0 = time.monotonic()
    max_split_difference = None
    max_official_difference = None
    # Use two 120³ inputs per frozen forward. Each cache file is written in sequential order.
    for start in range(0, n, 2):
        selected = entries[start:start + 2]
        raw, q = zip(*(rotate(raw_ct[i], points[i], k) for i, k in selected))
        q = np.stack(q)
        query_all[start:start + len(q)] = q
        normalized = measured_input(np.stack(raw), False, device)
        grid = make_grid(q, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, rope, shape = model.prepare_tokens_with_masks(normalized, view_kind="global")
            if shape != SHAPE:
                raise ValueError(f"Unexpected PS8 grid {shape}")
            current = dict(kwargs, rope=rope)
            checkpoint = None
            for j, block in enumerate(model.blocks):
                if j in cuts:
                    last = cuts[j]
                    dtype[last] = str(tokens.dtype).removeprefix("torch.")
                    arrays[last][start:start + len(q)] = tokens.float().cpu().numpy()
                    if start == 0:
                        checkpoint = (last, tokens.clone())
                tokens = block(tokens, **current)
            result = sample(model, model.norm(tokens), grid).cpu().numpy()
        arrays[0][start:start + len(q)] = result
        if start == 0:
            expected = sample_batch(model, np.stack(raw), q, False, device)
            max_official_difference = float(np.max(abs(result - expected)))
            if not np.allclose(result, expected, rtol=.002, atol=.0005):
                raise ValueError(f"Frozen cache changed official PS8 features, max {max_official_difference}")
            if checkpoint:
                last, state = checkpoint
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    replay = forward_suffix(model, state, grid, last, kwargs).cpu().numpy()
                max_split_difference = float(np.max(abs(result - replay)))
                if not np.allclose(replay, expected, rtol=.002, atol=.0005):
                    raise ValueError(f"Frozen prefix cannot reproduce released PS8, max {max_split_difference}")
        if (start + 2) % 64 == 0:
            print(f"PS8 cache {start + 2}/{n} {time.monotonic() - t0:.1f}s", flush=True)
    manifest = {}
    for last, a in arrays.items():
        a.flush()
        final = folder / f"last{last}.npy"
        (folder / f"last{last}.part.npy").replace(final)
        manifest[str(last)] = dict(file=final.name, file_bytes=final.stat().st_size,
                                   shape=list(a.shape), source_dtype=dtype[last])
    np.save(folder / "queries.npy", query_all)
    info = dict(identity=stamp, rows=n, arrays=manifest, seconds=time.monotonic() - t0,
                max_official_difference=max_official_difference, max_split_difference=max_split_difference)
    write_json(info_path, info)
    print(f"PS8 frozen cache {n} contexts, {est / 1024**3:.2f} GiB, {info['seconds']:.1f}s", flush=True)
    return info


def build_or_open(folder, stamp, model, raw_ct, points, entries, device, suffixes=SUFFIXES):
    with _exclusive(Path(folder) / "cache.lock"):
        return _serialize(Path(folder), stamp, model, raw_ct, points, entries, device, suffixes)
