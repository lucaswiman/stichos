"""Paired donor-only ink transfer for the shared 3D ViT encoder."""
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

from train_cubes import atomic, write_json

STEPS = 400
BATCH = 8
LR = 3e-4
WARMUP = 25
WEIGHT_DECAY = 0.05
CORE = slice(32, 96)


class InkHead(nn.Module):
    """Fuse ordered depth tokens and predict each pixel of an 8×8 patch."""

    def __init__(self, patch_shape=(8, 8, 8)):
        super().__init__()
        pz, py, px = patch_shape
        if (py, px) != (8, 8) or pz <= 0 or 16 % pz:
            raise ValueError("Expected an 8×8 in-plane patch and a depth dividing 16")
        self.depth_tokens = 16 // pz
        self.readout = nn.Linear(self.depth_tokens * 192, 8 * 8)

    def forward(self, tokens):
        batch = tokens.shape[0]
        features = tokens.reshape(batch, self.depth_tokens, 16, 16, 192)
        features = features.permute(0, 2, 3, 1, 4).reshape(batch, 16, 16, -1)
        pixels = self.readout(features).permute(0, 3, 1, 2)
        return F.pixel_shuffle(pixels.contiguous(), 8)[:, 0]


def normalize_ct(ct):
    """Standardize over all observed voxels of each unmasked stack."""
    ct = ct.float()
    variance, mean = torch.var_mean(ct, dim=(2, 3, 4), correction=0, keepdim=True)
    return (ct - mean) * variance.clamp_min(9).rsqrt()


def ink_logits(encoder, head, ct):
    with torch.autocast(ct.device.type, dtype=torch.bfloat16, enabled=ct.is_cuda):
        features = encoder(normalize_ct(ct))
        return head(features).float()


@torch.inference_mode()
def evaluate(encoder, head, data, manifest, predict=ink_logits):
    encoder.eval()
    head.eval()
    scores = torch.cat([
        predict(encoder, head, ct)[:, CORE, CORE].cpu()
        for ct in data["eval_ct"].split(BATCH)
    ]).numpy()
    labels = data["eval_label"][:, CORE, CORE].cpu().numpy()
    objects = np.asarray([row["object"] for row in manifest["eval"]])
    metrics = {}
    for obj in sorted(set(objects)):
        rows = objects == obj
        known = labels[rows] != 0
        y = labels[rows][known] == 2
        p = scores[rows][known]
        both_classes = y.any() and not y.all()
        metrics[str(obj)] = {
            "ap": float(average_precision_score(y, p)) if y.any() else (0.0 if len(y) else None),
            "auc": float(roc_auc_score(y, p)) if both_classes else None,
            "prevalence": float(y.mean()) if len(y) else None,
            "n": int(y.size),
        }
    return metrics, scores


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_transfer(initial_encoder, arm, seed, low, data, manifest, folder, extra_seconds=0.0,
                 head_factory=InkHead, predict=ink_logits):
    """Fit a fresh encoder copy and head, optionally extending scratch by timed updates.

    The caller supplies a fresh random encoder for the compute-matched arm. The
    first 400 steps use the same initialization and sampled crop sequence as the
    corresponding label budget of every other arm.
    """
    extra_seconds = float(extra_seconds)
    if not np.isfinite(extra_seconds) or extra_seconds < 0:
        raise ValueError("Extra transfer time must be finite and nonnegative")
    folder = Path(folder)
    budget = "low" if low else "full"
    tag = f"{arm}_{seed}_{budget}_tune"
    record_path = folder / f"{tag}.json"
    scores_path = folder / f"{tag}_scores.npy"
    weights_path = folder / f"{tag}.pt"
    if all(path.exists() for path in (record_path, scores_path, weights_path)):
        return json.loads(record_path.read_text())

    device = data["train_ct"].device
    encoder = deepcopy(initial_encoder).to(device).requires_grad_(True).train()
    torch.manual_seed(701 + seed)
    patch_shape = tuple(getattr(encoder, "patch_shape", (8, 8, 8)))
    head = head_factory(patch_shape).to(device)
    generator = torch.Generator(device=device).manual_seed(1025 + seed)
    eligible = torch.tensor(
        [i for i, row in enumerate(manifest["train"]) if not low or row["low"]],
        dtype=torch.long,
        device=device,
    )
    if not len(eligible):
        raise ValueError(f"No donor crops in the {budget} label budget")
    params = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)

    def update(step):
        optimizer.param_groups[0]["lr"] = LR * min(1.0, (step + 1) / WARMUP)
        indices = eligible[torch.randint(len(eligible), (BATCH,), generator=generator, device=device)]
        ct = data["train_ct"][indices]
        y = data["train_label"][indices]
        if step % 2:
            ct, y = ct.flip(-1), y.flip(-1)
        known = y != 0
        optimizer.zero_grad(set_to_none=True)
        logits = predict(encoder, head, ct)
        per_pixel = F.binary_cross_entropy_with_logits(logits, (y == 2).float(), reduction="none")
        loss = (per_pixel * known).sum() / known.sum().clamp_min(1)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

    synchronize(device)
    started = time.monotonic()
    for step in range(STEPS):
        update(step)
    synchronize(device)
    base_finished = time.monotonic()
    base_seconds = base_finished - started

    step = STEPS
    finished = base_finished
    deadline = base_finished + extra_seconds
    # Bound the number of queued updates and measure actual completed work.
    seconds_per_step = max(base_seconds / STEPS, 1e-6)
    while finished < deadline:
        remaining = deadline - finished
        count = min(8, max(1, int(remaining / seconds_per_step)))
        for _ in range(count):
            update(step)
            step += 1
        synchronize(device)
        now = time.monotonic()
        seconds_per_step = max((now - finished) / count, 1e-6)
        finished = now

    metrics, scores = evaluate(encoder, head, data, manifest, predict)
    checkpoint = {
        "encoder": {key: value.detach().cpu() for key, value in encoder.state_dict().items()},
        "head": {key: value.detach().cpu() for key, value in head.state_dict().items()},
    }
    atomic(scores_path, lambda f: np.save(f, scores))
    atomic(weights_path, lambda f: torch.save(checkpoint, f))
    record = dict(arm=arm, seed=seed, low=low, frozen=False, steps=step, batch=BATCH,
                  patch_shape=patch_shape,
                  seconds=finished - started, base_seconds=base_seconds,
                  base_steps=STEPS, extra_steps=step - STEPS, extra_seconds_requested=extra_seconds,
                  extra_seconds_actual=finished - base_finished, metrics=metrics)
    write_json(record_path, record)
    print("transfer", tag, step, round(record["seconds"], 2),
          {obj: value["ap"] for obj, value in metrics.items()}, flush=True)
    return record
