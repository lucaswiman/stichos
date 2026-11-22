"""Fit identical shallow probes on world-space and plane-conditioned DINOvol features."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dino_surface import (
    CACHE, MODELS, OUT, atomic_save, fit, load_backbone, load_patch,
    normalization, normalized_ct, pixels_from_token_grids, samples, score, training_pixels,
)
from dino_world import SIDE


def prepare_indexes(manifest, cap):
    lo, hi = manifest["eval_core"]
    points, labels, valid = {}, {}, {}
    indexes = {}
    for split in ("train", "eval"):
        points[split] = np.load(CACHE / f"{split}_world_points.npy", mmap_mode="r")
        lab = load_patch("label", split)[:, lo:hi, lo:hi]
        valid[split] = np.isfinite(points[split]).all(-1)
        labels[split] = np.where(valid[split], lab, 0)
        if split == "train":
            indexes[split] = training_pixels(labels[split], manifest[split], cap)
        else:
            indexes[split] = np.where(labels[split] != 0)
    atomic_save(OUT / "dino_world_eval_keep.npy", valid["eval"])
    return labels, points, indexes


def normalized_cubes(split):
    path = CACHE / f"{split}_world_norm.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    ct = np.load(CACHE / f"{split}_world_ct.npy", mmap_mode="r")
    temp = path.with_suffix(".part.npy")
    normalized = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=ct.shape)
    for idx, values in enumerate(normalization(ct)):
        normalized[idx] = values
    normalized.flush()
    del normalized
    temp.replace(path)
    return np.load(path, mmap_mode="r")


@torch.inference_mode()
def extract(points, indexes, kinds, batch, device):
    ct = {split: normalized_cubes(split) for split in ("train", "eval")}
    for kind in kinds:
        pending = [s for s in ct if not (CACHE / f"{kind}_{s}_world_features.npy").exists()]
        if not pending:
            continue
        encoder = load_backbone(kind, device)
        for split in pending:
            start = time.monotonic()
            idx, ry, cx = indexes[split]
            counts = np.bincount(idx, minlength=len(ct[split]))
            offsets = np.r_[0, counts.cumsum()]
            active = np.flatnonzero(counts)
            output = np.empty((len(idx), 864), dtype=np.float16)
            for start_batch in range(0, len(active), batch):
                batch_rows = active[start_batch:start_batch + batch]
                measured = torch.from_numpy(np.array(ct[split][batch_rows])).to(device, torch.float32)[:, None]
                max_queries = counts[batch_rows].max()
                query = np.zeros((len(batch_rows), max_queries, 3), dtype=np.float32)
                for j, index in enumerate(batch_rows):
                    start_row, stop_row = offsets[index:index + 2]
                    found = points[split][index, ry[start_row:stop_row], cx[start_row:stop_row]]
                    query[j, :len(found)] = 2 * (found[:, ::-1] + 0.5) / SIDE - 1
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    result = encoder.forward_features(measured, view_kind="global")["x_norm_patchtokens"]
                grid = result.reshape(len(measured), SIDE//8, SIDE//8, SIDE//8, 864)
                grid = grid.permute(0, 4, 1, 2, 3).contiguous().float()
                index = torch.from_numpy(query).to(device)[:, None, None]
                raw = F.grid_sample(grid, index, mode="bilinear", padding_mode="border",
                                    align_corners=False)[:, :, 0, 0].transpose(1, 2).cpu().numpy()
                for j, i in enumerate(batch_rows):
                    output[offsets[i]:offsets[i + 1]] = raw[j, :counts[i]]
            if not np.isfinite(output).all():
                raise FloatingPointError(f"Nonfinite world features for {split}, {kind}")
            atomic_save(CACHE / f"{kind}_{split}_world_features.npy", output)
            print(kind, split, len(active), len(idx), "cubes, queries",
                  round(time.monotonic() - start, 1), "s", flush=True)
        del encoder


def features(kind, representation, split, inds, raw, lo):
    n = len(inds[0])
    if kind is None:
        return raw[inds[0], inds[1] + lo, inds[2] + lo].astype(np.float32)
    if representation == "world":
        return np.load(CACHE / f"{kind}_{split}_world_features.npy", mmap_mode="r").astype(np.float32)
    grids = np.load(CACHE / f"{kind}_{split}_surface.npy", mmap_mode="r")
    result = np.empty((n, 864), dtype=np.float32)
    for start in range(0, n, 4096):
        sl = slice(start, start + 4096)
        idx, y, x = [a[sl] for a in inds]
        result[sl] = pixels_from_token_grids(grids, idx, y + lo, x + lo)
    return result


def predict(matrix, weight, intercept):
    with torch.inference_mode():
        return (torch.from_numpy(matrix) @ weight + intercept).sigmoid().numpy()


def probe(manifest, labels, inds, kinds, device):
    lo, hi = manifest["eval_core"]
    src_obj, dst_obj = [np.asarray([q["object"] for q in manifest[s]]) for s in ("train", "eval")]
    test_truth, train_truth = labels["eval"], labels["train"][inds["train"]] == 2
    low = np.asarray([q["low"] for q in manifest["train"]])[inds["train"][0]]
    # Raw CT shallow paths use the same measured profiles, crop normalization
    # and labelled positions as the identical reference.
    raw = {s: normalized_ct(s) for s in ("train", "eval")}
    raw_samples = {s: features(None, None, s, inds[s], raw[s], lo) for s in raw}
    result_rows = []
    data_rows = {}
    settings = [(None, "shared")]
    settings.extend((name, ctx) for ctx in ("world", "surface") for name in kinds)
    for name, context in settings:
        formats = [False, True] if name else [True]
        backing = {s: features(name, context, s, inds[s], raw[s], lo) if name else raw_samples[s] for s in raw}
        for skip in formats:
            measured = ({s: np.concatenate((backing[s], raw_samples[s]), axis=1) for s in raw}
                        if name and skip else backing)
            method = name + ("+raw" if skip else "") if name else "raw"
            for budget, use in [(10, low), (100, np.ones(len(low), dtype=bool))]:
                coefficient, intercept = fit(measured["train"][use], train_truth[use], device)
                prob = predict(measured["eval"], coefficient, intercept)
                maps = np.full(test_truth.shape, np.nan, dtype=np.float32)
                maps[inds["eval"]] = prob
                atomic_save(OUT / f"dino_world_prob_{context}_{method}_{budget}.npy", maps)
                res = dict(context=context, method=method, donor_budget_pct=budget)
                for obj in np.unique(dst_obj):
                    res[obj] = score(maps, test_truth, (dst_obj == obj)[:, None, None])
                result_rows.append(res)
                print(context, method, budget, {k: round(v["ap"], 4) for k, v in res.items() if isinstance(v, dict)},
                      flush=True)
                data_rows[budget] = {obj: dict(pixels=int((src_obj[inds["train"][0][use]] == obj).sum()),
                                               regions=len({manifest["train"][i]["segment"] for i in
                                                            set(inds["train"][0][use]) if src_obj[i] == obj}))
                                     for obj in np.unique(src_obj)}
    result = dict(train=data_rows, rows=result_rows,
                  context="96-cubed ZYX world volume at 9.6 µm with trilinear token sampling on source geometry",
                  full_eval_ct_positions=int((load_patch("label", "eval")[:, lo:hi, lo:hi] != 0).sum()),
                  world_eval_ct_positions=len(inds["eval"][0]))
    (OUT / "dino_world_results.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--device", default="cuda")
    p.add_argument("--kinds", nargs="+", choices=MODELS, default=MODELS)
    args = p.parse_args()
    torch.set_num_threads(4)
    manifest = samples()
    labels, points, indices = prepare_indexes(manifest, args.cap)
    extract(points, indices, args.kinds, args.batch, torch.device(args.device))
    probe(manifest, labels, indices, args.kinds, torch.device(args.device))


if __name__ == "__main__":
    main()
