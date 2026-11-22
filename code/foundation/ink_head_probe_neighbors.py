"""Frozen early, middle and final block transfer with local 3×3 token context."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ink_head_probe import (ARMS, CORE, RIDGE, SEEDS, TOKEN_CORE, as_stacks, group_metrics,
                            model_for, phases)
from train_cubes import OUT, write_json
from transformer_model import DIM
from transformer_transfer import normalize_ct

BLOCKS = (0, 2, 5)


@torch.inference_mode()
def blocks(model, ct, indices, device, batch):
    state = {}
    handles = [model.blocks[layer].register_forward_hook(
        lambda module, args, output, layer=layer: state.__setitem__(layer, output))
        for layer in BLOCKS[:-1]]
    features = {layer: [] for layer in BLOCKS}
    try:
        for part in np.array_split(indices, (len(indices) + batch - 1) // batch):
            cubes = torch.from_numpy(ct[part]).to(device).permute(0, 3, 1, 2).unsqueeze(1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                state[BLOCKS[-1]] = model(normalize_ct(cubes))  # Same final norm as fixed downstream reader.
            for layer in BLOCKS:
                feat = state[layer].reshape(-1, 2, 16, 16, DIM)
                features[layer].append(feat.permute(0, 1, 4, 2, 3).reshape(-1, 2 * DIM, 16, 16).cpu())
    finally:
        for handle in handles:
            handle.remove()
    return {k: torch.cat(v) for k, v in features.items()}


def context(features, radius, device):
    local = features.to(device, dtype=torch.float32)
    if not radius:
        return local.permute(0, 2, 3, 1)
    size = 2 * radius + 1
    patches = F.unfold(local, kernel_size=size, padding=radius)
    return patches.transpose(1, 2).reshape(len(local), 16, 16, -1)


def fit(features, radius, labels, device):
    phase = phases(labels[:, CORE, CORE])
    known = np.all(phase != 0, axis=-1)
    mask = torch.from_numpy(known).to(device)
    x = torch.cat([context(p, radius, device)[:, TOKEN_CORE, TOKEN_CORE][m]
                   for p, m in zip(features.split(32), mask.split(32))])
    y = torch.from_numpy((phase[known] == 2).astype(np.float32)).to(device)
    mx, my = x.mean(0), y.mean(0)
    x -= mx
    y -= my
    scale = x.square().mean(0).sqrt().clamp_min(1e-5)
    x /= scale
    gram = x.T @ x
    gram.diagonal().add_(RIDGE * len(x))
    w = torch.linalg.solve(gram, x.T @ y) / scale[:, None]
    return w, my - mx @ w


def predict(features, fit, radius, device):
    scores = []
    w, bias = fit
    for part in features.split(32):
        values = context(part, radius, device) @ w + bias
        scores.append(values.reshape(-1, 16, 16, 8, 8).permute(0, 1, 3, 2, 4)
                      .reshape(-1, 128, 128).cpu().numpy())
    return np.concatenate(scores)


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    root = args.data_root
    manifest = json.loads((root / "manifest.json").read_text())
    split = json.loads((root / "seen_scroll_data/data.json").read_text())
    train, cal = (np.asarray(split[key]) for key in ("adapt_indices", "calibration_indices"))
    ct, target = [as_stacks(root / f"{name}_ct.npy") for name in ("train", "eval")]
    labels, target_labels = [np.load(root / f"{name}_label.npy", mmap_mode="r")
                             for name in ("train", "eval")]
    donor_objects, target_objects = [np.array([r["object"] for r in manifest[name]])
                                     for name in ("train", "eval")]
    summary = {}
    for seed in SEEDS:
        summary[str(seed)] = {}
        for arm in ARMS:
            model = model_for(root, arm, seed, device)
            xa = blocks(model, ct, train, device, args.batch)
            xf = blocks(model, ct, cal, device, args.batch)
            xt = blocks(model, target, np.arange(len(target)), device, args.batch)
            result = {}
            for block in BLOCKS:
                result[str(block)] = {}
                for radius in (0, 1):
                    w = fit(xa[block], radius, labels[train], device)
                    donor = group_metrics(predict(xf[block], w, radius, device),
                                          labels[cal], donor_objects[cal], shifted=False)
                    targets = group_metrics(predict(xt[block], w, radius, device),
                                            target_labels, target_objects, shifted=True)
                    result[str(block)][str(radius)] = dict(donor=donor, targets=targets)
            print(f"seed {seed}, {arm}: finished early/mid/final 1×1 and 3×3", flush=True)
            summary[str(seed)][arm] = result
            write_json(root / "ink_heads" / "neighbor_results.json", dict(results=summary,
                       blocks=BLOCKS, radius=[0, 1], ridge=RIDGE, fit_crops=len(train)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
