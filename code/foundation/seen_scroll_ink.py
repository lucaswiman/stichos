"""Donor-only ink adaptation and calibration for a seen-scroll encoder."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from train_cubes import atomic, write_json
from transformer_transfer import BATCH, CORE, WEIGHT_DECAY, InkHead, ink_logits, synchronize


STEPS = 1600
WARMUP = 40
HEAD_LR = 3e-4
LAST_LR = 3e-5
FLOOR = .10
SAVE_EVERY = 400
SLOPE_BOUNDS = (.02, 20.0)
INTERCEPT_BOUNDS = (-20.0, 20.0)


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_tensors(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        digest.update(repr((name, tuple(tensor.shape), str(tensor.dtype))).encode())
        # Chunk along sample count so hashing cached crops does not make another GPU copy.
        parts = tensor.detach().split(16) if tensor.ndim else (tensor.detach(),)
        for part in parts:
            array = part.cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            digest.update(array)
    return digest.hexdigest()


def _indices(split, key, size):
    values = np.asarray(split[key])
    if (values.ndim != 1 or not len(values) or not np.issubdtype(values.dtype, np.integer)
            or (values < 0).any() or (values >= size).any() or len(np.unique(values)) != len(values)):
        raise ValueError(f"Invalid or duplicate donor crop indices in {key}")
    return values.astype(np.int64, copy=False)


def _factor(update):
    if update <= WARMUP:
        return update / WARMUP
    angle = math.pi * (update - WARMUP) / (STEPS - WARMUP)
    return FLOOR + (1 - FLOOR) * (1 + math.cos(angle)) / 2


@torch.inference_mode()
def _core_logits(encoder, head, cubes):
    encoder.eval()
    head.eval()
    return torch.cat([ink_logits(encoder, head, stack)[:, CORE, CORE].cpu()
                      for stack in cubes.split(BATCH)]).numpy()


@torch.inference_mode()
def _calibration_points(encoder, head, cubes, labels, indices):
    scores, truth = [], []
    encoder.eval()
    head.eval()
    for part in indices.split(BATCH):
        y = labels[part, CORE, CORE]
        marked = y != 0
        # Copy just the marked calibration values and scores to the CPU.
        scores.append(ink_logits(encoder, head, cubes[part])[:, CORE, CORE][marked].cpu().numpy())
        truth.append((y[marked] == 2).cpu().numpy())
    return np.concatenate(scores), np.concatenate(truth)


def _calibrate(scores, target, crops):
    """Fit monotone Platt calibration against marks from donor calibration cores."""
    scores = np.asarray(scores, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if not np.isfinite(scores).all() or not (0 < target.sum() < target.size):
        raise ValueError("Calibration requires finite logits and both marked donor classes")

    def loss(parameters):
        slope, intercept = parameters
        z = slope * scores + intercept
        nll = np.mean(np.logaddexp(0, z) - target * z)
        residual = expit(z) - target
        return nll, np.array([np.mean(residual * scores), np.mean(residual)])

    opt = minimize(loss, (1.0, 0.0), jac=True, method="L-BFGS-B",
                   bounds=(SLOPE_BOUNDS, INTERCEPT_BOUNDS), options={"ftol": 1e-12, "gtol": 1e-8})
    if not opt.success or not np.isfinite([*opt.x, opt.fun]).all():
        raise RuntimeError(f"Donor calibration did not converge: {opt.message}")
    slope, intercept = map(float, opt.x)
    raw, fitted = expit(scores), expit(slope * scores + intercept)
    return {
        "slope": slope, "intercept": intercept, "cohort": "held-out donor marks in central 64×64 cores",
        "crops": int(crops), "known_pixels": int(target.size), "positive_pixels": int(target.sum()),
        "donor_prevalence": float(target.mean()), "raw_nll": float(loss((1.0, 0.0))[0]),
        "calibrated_nll": float(opt.fun), "raw_brier": float(np.mean((raw - target) ** 2)),
        "calibrated_brier": float(np.mean((fitted - target) ** 2)),
    }


def _checkpoint(encoder, head):
    return {"encoder": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
            "head": {k: v.detach().cpu() for k, v in head.state_dict().items()}}


def fit_ink(encoder, mode, seed, train_ct, train_label, eval_ct, split, folder, device):
    """Adapt on split donor labels and predict unlabeled target CT cores."""
    if mode not in ("head", "last"):
        raise ValueError("Seen-scroll ink mode must be head or last")
    seed = int(seed)
    device = torch.device(device)
    if (train_ct.shape[1:] != (1, 16, 128, 128) or eval_ct.shape[1:] != (1, 16, 128, 128)
            or train_label.shape != (len(train_ct), 128, 128) or not len(eval_ct)
            or any(t.device.type != device.type for t in (train_ct, train_label, eval_ct))
            or len({train_ct.device, train_label.device, eval_ct.device}) != 1
            or (device.index is not None and device.index != train_ct.device.index)):
        raise ValueError("Expected same-device CT [N,1,16,128,128] and aligned donor labels")
    device = train_ct.device
    adap = _indices(split, "adapt_indices", len(train_ct))
    cal = _indices(split, "calibration_indices", len(train_ct))
    if np.intersect1d(adap, cal).size:
        raise ValueError("Adaptation and calibration donor crops overlap")
    # Upstream splitting is by segment. Check explicit segment lists if supplied.
    seg_a, seg_b = split.get("adapt_segments"), split.get("calibration_segments")
    if seg_a is not None and seg_b is not None and not set(seg_a).isdisjoint(seg_b):
        raise ValueError("Adaptation and calibration donor segments overlap")
    adaptation_ids = torch.as_tensor(adap, device=device)
    calibration_ids = torch.as_tensor(cal, device=device)
    a_y = train_label[adaptation_ids]
    c_y = train_label[calibration_ids, CORE, CORE]
    if any(not bool(((y == 0) | (y == 1) | (y == 2)).all()) for y in (a_y, c_y)):
        raise ValueError("Donor labels must be 0 unknown, 1 background or 2 ink")
    adaptation_counts = {name: int((a_y == value).sum())
                         for name, value in (("background", 1), ("ink", 2))}
    if not all(adaptation_counts.values()) or not bool((c_y == 1).any() & (c_y == 2).any()):
        raise ValueError("Adaptation marks and calibration core marks must each contain both classes")
    del a_y, c_y

    folder = Path(folder)
    stem = folder / f"{mode}_{seed}"
    weights_path, record_path = stem.with_suffix(".pt"), stem.with_suffix(".json")
    logits_path = folder / f"{stem.name}_logits.npy"
    probs_path = folder / f"{stem.name}_prob.npy"
    resume_path = folder / f".{stem.name}_resume.pt"
    patch = tuple(getattr(encoder, "patch_shape", (8, 8, 8)))
    # Initialize on CPU, so the two modes share head weights across GPU types as well.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(701 + seed)
        head = InkHead(patch)
    init_head = _hash_tensors(head.state_dict().items())
    sequence = adap[np.random.default_rng(51000 + seed).integers(len(adap), size=(STEPS, BATCH))]
    sequence_sha = hashlib.sha256(sequence.tobytes()).hexdigest()
    identity = {
        "mode": mode, "seed": seed, "patch_shape": list(patch), "steps": STEPS, "batch": BATCH,
        "adapt_indices": adap.tolist(), "calibration_indices": cal.tolist(), "donor_sequence_sha256": sequence_sha,
        "head_initial_sha256": init_head, "encoder_initial_sha256": _hash_tensors(encoder.state_dict().items()),
        "inputs_sha256": _hash_tensors((("donor_ct", train_ct), ("donor_labels", train_label), ("target_ct", eval_ct))),
        "implementation_sha256": _hash_file(__file__),
    }
    if record_path.is_file():
        saved = json.loads(record_path.read_text())
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError(f"Existing result uses a different input or schedule: {record_path}")
        paths = (weights_path, logits_path, probs_path)
        if all(path.is_file() and _hash_file(path) == saved["artifact_sha256"][path.name] for path in paths):
            resume_path.unlink(missing_ok=True)
            return saved

    model = deepcopy(encoder).to(device).requires_grad_(False).eval()
    head.to(device)
    if mode == "last":
        for module in (model.blocks[-1], model.norm):
            module.requires_grad_(True)
            module.train()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    frozen = [(name, p) for name, p in model.named_parameters() if not p.requires_grad]
    fixed_state = frozen + list(model.named_buffers())
    before = _hash_tensors(fixed_state)
    groups = [dict(params=list(head.parameters()), lr=HEAD_LR)]
    if trainable:
        groups.append(dict(params=[p for _, p in trainable], lr=LAST_LR))
    params = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    donor_batches = torch.as_tensor(sequence, device=device)

    step, seconds = 0, 0.0
    if resume_path.is_file():
        saved = torch.load(resume_path, weights_only=True, map_location="cpu")
        if saved["identity"] != identity:
            raise ValueError(f"Resume state uses a different input or schedule: {resume_path}")
        model.load_state_dict(saved["encoder"], strict=True)
        head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        step, seconds = saved["step"], saved["seconds"]
        if _hash_tensors(fixed_state) != before:
            raise ValueError(f"Frozen encoder state changed in {resume_path}")

    synchronize(device)
    tick = time.monotonic()
    for step in range(step + 1, STEPS + 1):
        factor = _factor(step)
        for group, rate in zip(optimizer.param_groups, (HEAD_LR, LAST_LR)):
            group["lr"] = rate * factor
        indices = donor_batches[step - 1]
        ct, y = train_ct[indices], train_label[indices]
        if step % 2 == 0:
            ct, y = ct.flip(-1), y.flip(-1)
        known = y != 0
        optimizer.zero_grad(set_to_none=True)
        logits = ink_logits(model, head, ct)
        loss_map = F.binary_cross_entropy_with_logits(logits, (y == 2).float(), reduction="none")
        loss = (loss_map * known).sum() / known.sum().clamp_min(1)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if step % SAVE_EVERY == 0 and step < STEPS:
            synchronize(device)
            seconds += time.monotonic() - tick
            checkpoint = dict(_checkpoint(model, head), identity=identity, optimizer=optimizer.state_dict(),
                              step=step, seconds=seconds)
            atomic(resume_path, lambda f: torch.save(checkpoint, f))
            del checkpoint
            tick = time.monotonic()
    synchronize(device)
    seconds += time.monotonic() - tick
    after = _hash_tensors(fixed_state)
    if after != before:
        raise RuntimeError("Frozen encoder parameter or buffer bytes changed during adaptation")

    cal_scores, cal_target = _calibration_points(model, head, train_ct, train_label, calibration_ids)
    calibration = _calibrate(cal_scores, cal_target, len(cal))
    logits = _core_logits(model, head, eval_ct)
    if not np.isfinite(logits).all():
        raise RuntimeError("Nonfinite target predictions")
    probability = expit(calibration["slope"] * logits.astype(np.float64) + calibration["intercept"]).astype(np.float32)
    state = _checkpoint(model, head)
    state["calibration"] = {name: calibration[name] for name in ("slope", "intercept")}
    atomic(weights_path, lambda f: torch.save(state, f))
    atomic(logits_path, lambda f: np.save(f, logits))
    atomic(probs_path, lambda f: np.save(f, probability))
    result = {
        **identity, "seconds": seconds, "calibration": calibration, "adaptation_labels": adaptation_counts,
        "device": str(device), "calibration_donor_only": True, "target_shape": list(logits.shape),
        "optimizer": {"kind": "AdamW", "head_lr": HEAD_LR, "last_lr": LAST_LR if trainable else None,
                      "weight_decay": WEIGHT_DECAY, "gradient_clip": 1.0, "warmup": WARMUP,
                      "schedule": "cosine after warmup", "final_lr_fraction": FLOOR},
        "augmentation": "horizontal flip on even one-based updates",
        "parameters": {"encoder_trainable": sum(p.numel() for _, p in trainable),
                       "encoder_frozen": sum(p.numel() for _, p in frozen),
                       "head_trainable": sum(p.numel() for p in head.parameters()),
                       "encoder_trainable_tensors": [name for name, _ in trainable],
                       "encoder_frozen_tensors": len(frozen),
                       "encoder_verified_buffers": len(list(model.buffers()))},
        "frozen_sha256_before": before, "frozen_sha256_after": after, "frozen_bytes_unchanged": True,
        "artifact_sha256": {p.name: _hash_file(p) for p in (weights_path, logits_path, probs_path)},
    }
    write_json(record_path, result)
    resume_path.unlink(missing_ok=True)
    return result
