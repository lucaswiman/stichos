"""One resumable DGX job for donor-only native PS8 ink adaptation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overnight_native_cache import SUFFIXES, build_or_open, context, forward_suffix, make_grid
from paris_transfer import ROOT, open_encoder, sha256
from paris_transfer_report import block_weights, bootstrap
from train_cubes import atomic, write_json

ORDER = [(0, "bce"), (1, "bce"), (1, "boundary"), (0, "boundary")]
ORDER.extend((last, loss) for last in (2, 4, 8) for loss in ("bce", "boundary"))
SCHEDULE = [(seed, last, loss, 4, 3200) for seed in range(8) for last, loss in ORDER]
SCHEDULE.extend((seed, last, loss, 1, 3200) for seed in range(4) for last, loss in ORDER)
SCHEDULE.extend((seed, last, loss, 4, 6400) for seed in range(4) for last, loss in ORDER if last)
SCHEDULE.extend((seed, last, loss, 4, 3200) for seed in range(8, 24) for last, loss in ORDER)
SCHEDULE.extend((4, last, loss, 4, 6400) for last, loss in ORDER if last)
JOB_COUNT = len(SCHEDULE)
ARMS = ("Paris4_w00", "Paris4_w01", "pooled")
PRIMARY = 1
TARGET_LABELS = "target_truth.npz"
DONOR_SPLIT_SEED = 811373
BATCH = 8
WARMUP = 100
HEAD_LR = 2e-3
LAST_LR = 1e-5
BOUNDARY_SCALE = .5
DEFAULT_DATA = ROOT / "data/paris_transfer"


def job_config(job):
    if not 0 <= job < JOB_COUNT:
        raise ValueError(f"Job ordinal must be in 0–{JOB_COUNT - 1}")
    seed, layers, objective, views, updates = SCHEDULE[job]
    return dict(seed=seed, layers=layers, objective=objective, views=views, updates=updates, batch=BATCH,
                head_lr=HEAD_LR, suffix_lr=LAST_LR if layers else None,
                boundary_weight=BOUNDARY_SCALE if objective == "boundary" else 0.0)


def read(path):
    return json.loads(path.read_text())


def donor_split(rows, donor, known, ink):
    rng = np.random.default_rng(DONOR_SPLIT_SEED)
    fit, val, support = [], [], {}
    owners = np.asarray([rows[i]["object"] for i in donor])
    for name in sorted(set(owners)):
        ids = np.flatnonzero(owners == name)
        blocks = {}
        for j in ids:
            row = rows[donor[j]]
            key = (row["segment"], *row["block"])
            blocks.setdefault(key, []).append(int(j))
        keys = sorted(blocks)
        k = max(1, len(keys) // 3)
        order = rng.permutation(len(keys))
        held = [i for pos in order[:k] for i in blocks[keys[pos]]]
        train = [i for pos in order[k:] for i in blocks[keys[pos]]]
        # Different charts may approach one another in physical space.
        keep = []
        starts = np.asarray([rows[donor[j]]["start_zyx"] for j in held])
        for i in train:
            row = rows[donor[i]]
            loc = np.asarray(row["start_zyx"])
            if not np.any(np.all(np.abs(starts - loc) < 120, axis=1)):
                keep.append(i)
        fit.extend(keep)
        val.extend(held)
        support[str(name)] = dict(fit_sites=len(keep), held_sites=len(held),
                                 blocked_sites=len(train)-len(keep), held_blocks=k)
        for tag, ix in (("fit", keep), ("held", held)):
            pos = int((ink[ix] & known[ix]).sum())
            n = int(known[ix].sum())
            if not 0 < pos < n:
                raise ValueError(f"Both marked classes required in {name} {tag}")
            support[str(name)][tag + "_pixels"] = n
            support[str(name)][tag + "_ink"] = pos
    return np.asarray(sorted(fit)), np.asarray(sorted(val)), owners, support


def neighbor_pairs(device):
    cells = np.arange(144).reshape(12, 12)
    a, b = [], []
    for lag in (1, 2):
        a.extend((cells[:-lag, :].ravel(), cells[:, :-lag].ravel()))
        b.extend((cells[lag:, :].ravel(), cells[:, lag:].ravel()))
    return [torch.from_numpy(np.concatenate(x)).to(device) for x in (a, b)]


def donor_loss(pred, mark, known, pairs, boundary):
    z, y, m = pred.flatten(1), mark.flatten(1), known.flatten(1)
    bce = F.binary_cross_entropy_with_logits(z, y.float(), reduction="none")
    base = (bce * m).sum() / m.sum().clamp_min(1)
    if not boundary:
        return base
    a, b = pairs
    selected = m[:, a] & m[:, b] & (y[:, a] != y[:, b])
    difference = (z[:, a] - z[:, b]) * (y[:, a].float() * 2 - 1)
    rank = (F.softplus(-difference) * selected).sum() / selected.sum().clamp_min(1)
    return base + BOUNDARY_SCALE * rank


def digest_parameters(items):
    ref = hashlib.sha256()
    for name, tensor in items:
        part = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        ref.update(name.encode())
        ref.update(part)
    return ref.hexdigest()


def forward(model, head, cache, grid, last, kwargs, depth=None):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        feature = forward_suffix(model, cache, grid, last, kwargs) if last else cache
        if depth is not None:
            feature = feature[:, depth]
        logits = head(feature).float().squeeze(-1)
    return logits


@torch.inference_mode()
def predict(model, head, cached, grid, last, kwargs, indices, batch, depth=None):
    return torch.cat([forward(model, head, cached[ix], grid[ix], last, kwargs, depth).cpu()
                      for ix in indices.split(batch)]).numpy()


def validation_metrics(scores, known, ink, owners):
    result = {}
    for name in sorted(set(owners)) + ["pooled"]:
        group = owners == name if name != "pooled" else np.ones(len(scores), bool)
        mark, pred = ink[group][known[group]], scores[group][known[group]]
        if not (mark.any() and not mark.all()):
            continue
        result[str(name)] = dict(ap=float(average_precision_score(mark, pred)),
                                 auc=float(roc_auc_score(mark, pred)), n=len(mark))
    return result


def checkpoint(model, head, train_names):
    return {"suffix": {k: v.detach().cpu() for k, v in model.named_parameters() if k in train_names},
            "head": {k: v.detach().cpu() for k, v in head.state_dict().items()}}


def restore(saved, model, head, names):
    missing = set(saved["suffix"]) ^ names
    if missing:
        raise ValueError(f"Resume uses different suffix weights: {sorted(missing)}")
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in names:
                p.copy_(saved["suffix"][k])
    head.load_state_dict(saved["head"], strict=True)


def score_target(data, rows, target_ids, scores):
    # This is reached after the fixed checkpoint and predictions have been written.
    with np.load(data / TARGET_LABELS, allow_pickle=False) as archive:
        main, known, ink = [archive[key] for key in ("index", "known", "ink")]
    align = {int(i): j for j, i in enumerate(target_ids)}
    shifts = {(r["pair"], int(r["shift_yx"][1])): align[i]
              for i,r in enumerate(rows) if r["role"] == "shifted"}
    if len(main) != 71 or any(rows[i]["role"] != "target" for i in main):
        raise ValueError("Expected the locked Paris4 target indices")
    cohorts = np.array([rows[i]["cohort"] for i in main])
    ref = {}
    for name in ARMS:
        use = cohorts == name if name != "pooled" else np.ones(len(cohorts), bool)
        mask, y = known[use], ink[use]
        primary = [align[i] for i in main[use]]
        left = [shifts[i, -64] for i in main[use]]
        right = [shifts[i, 64] for i in main[use]]
        w = block_weights(cohorts[use])
        actual = y[mask]
        depth_metrics = {}
        for d in range(3):
            arrays = [scores[ix, d] for ix in (primary, left, right)]
            ap, ap_left, ap_right = [float(average_precision_score(actual, a[mask])) for a in arrays]
            boots = [bootstrap(a, y, mask, w) for a in arrays]
            diff = boots[0] - .5 * (boots[1] + boots[2])
            shift_mean = .5 * (ap_left + ap_right)
            depth_metrics[str((-57.6, 0.0, 57.6)[d])] = dict(
                ap=ap, auc=float(roc_auc_score(actual, arrays[0][mask])), prevalence=float(actual.mean()),
                ap_left=ap_left, ap_right=ap_right, ap_shift_mean=shift_mean, ap_minus_shift=ap-shift_mean,
                ap_minus_shift_interval=np.nanquantile(diff,[.025,.975]).tolist(),
                pixels=len(actual), blocks=int(use.sum()))
        ref[name] = depth_metrics["0.0"] | {"depths": depth_metrics}
    return ref


def run(args):
    config = job_config(args.job)
    if args.smoke:
        config = config | {"updates": 8}
    data, out = args.data, args.out
    folder = out / "jobs" / f"{args.job:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "result.json"
    if dest.is_file():
        saved = read(dest)
        if (saved["config"] != config or saved["smoke"] != args.smoke or
                saved["worker_sha256"] != sha256(__file__)):
            raise ValueError(f"Output already belongs to a different job at {dest}")
        return

    raw = np.load(data / "ct.npy", mmap_mode="r", allow_pickle=False)
    plan = read(data / "plan.json")
    rows = plan["rows"]
    donor_rows = np.asarray([i for i,r in enumerate(rows) if r["role"] == "donor"], dtype=np.int64)
    targets = np.asarray([i for i,r in enumerate(rows) if r["role"] != "donor"], dtype=np.int64)
    if len(donor_rows) != 78 or len(targets) != 213 or plan["depths_um"] != [-57.6, 0.0, 57.6]:
        raise ValueError("Expected the registered 78 donor and 213 target/control contexts")
    with np.load(data / "regions.npz", allow_pickle=False) as pack:
        points = pack["points"]
    with np.load(data / "donor_truth.npz", allow_pickle=False) as pack:
        ids, known, ink = [pack[k] for k in ("index", "known", "ink")]
    if not np.array_equal(ids, donor_rows) or {rows[i]["object"] for i in donor_rows} != {
        "PHerc0841", "PHerc0814", "PHerc1667"
    }:
        raise ValueError("Unexpected donor label scope")
    train, hold, owners, donor_support = donor_split(rows, donor_rows, known, ink)
    if args.smoke:
        train = np.concatenate([train[owners[train] == name][:2] for name in sorted(set(owners))])
        hold = np.concatenate([hold[owners[hold] == name][:2] for name in sorted(set(owners))])
        targets = targets[:3]

    seed, last, batch, updates = (config[k] for k in ("seed", "layers", "batch", "updates"))
    # All jobs share the four rotating-cube prefix cache. The one-view ablation
    # draws from its original-orientation entries.
    use_donors = np.arange(len(donor_rows)) if not args.smoke else np.sort(np.r_[train, hold])
    entries = [(int(donor_rows[j]), k) for j in use_donors for k in range(4)]
    entries.extend((int(i), 0) for i in targets)
    position = {key: n for n, key in enumerate(entries)}
    assets = {name: sha256(data / name) for name in ("ct.npy", "plan.json", "regions.npz", "donor_truth.npz")}
    identity = {
        "data_sha256": assets, "weights_sha256": sha256(args.weights),
        "cache_implementation_sha256": sha256(Path(__file__).with_name("overnight_native_cache.py")),
        "cache_entries": [list(item) for item in entries],
    }
    stamp = dict(identity=identity, worker_sha256=sha256(__file__), config=config, train=train.tolist(),
                 donor_validation=hold.tolist())
    plan_path = folder / "locked.json"
    if plan_path.is_file() and read(plan_path) != stamp:
        raise ValueError(f"Restart does not match the locked protocol for {folder}")
    write_json(plan_path, stamp)
    device = torch.device("cuda")
    model, released = open_encoder("ps8", args.weights, args.source, device)
    cuts = SUFFIXES if not args.smoke else ((last,) if last else ())
    cache_folder = out / ("smoke_cache" if args.smoke else "prefix_cache")
    cache_info = build_or_open(cache_folder, dict(identity, suffixes=list(cuts)), model, raw, points, entries, device, cuts)
    tensor_info = cache_info["arrays"][str(last)]
    mapped = np.load(cache_folder / tensor_info["file"], mmap_mode="c", allow_pickle=False)
    feature = torch.from_numpy(mapped).to(device=device, dtype=getattr(torch, tensor_info["source_dtype"]))
    grid = make_grid(np.load(cache_folder / "queries.npy", allow_pickle=False), device)
    kwargs = context(model)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17701 + seed)
        head = nn.Linear(864, 1)
    initial_head = digest_parameters(head.named_parameters())
    head.to(device)
    if last:
        for block in model.blocks[-last:]:
            block.requires_grad_(True)
        model.norm.requires_grad_(True)
    trainable = {k: v for k,v in model.named_parameters() if v.requires_grad}
    names = set(trainable)
    fixed = [(k, v) for k,v in model.named_parameters() if k not in names]
    fixed += list(model.named_buffers())
    frozen_start = digest_parameters(fixed)
    groups = [dict(params=list(head.parameters()), lr=HEAD_LR)]
    if last:
        groups.append(dict(params=list(trainable.values()), lr=LAST_LR))
    params = [p for group in groups for p in group["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=.04, fused=True)

    rng = np.random.default_rng(41413 + seed)
    draw = train[rng.integers(len(train), size=(updates, batch))]
    views = rng.integers(config["views"], size=draw.shape)
    order = hashlib.sha256(np.stack((draw, views)).tobytes()).hexdigest()
    crop_index = np.asarray([[position[int(donor_rows[i]), int(v)] for i,v in zip(di,vi)]
                             for di,vi in zip(draw,views)])
    fit_x, fit_y, val_x, test_x = [torch.as_tensor(a, device=device) for a in (
        crop_index, draw, [position[int(donor_rows[i]), 0] for i in hold],
        [position[int(i), 0] for i in targets])]
    truth, mask = [torch.from_numpy(a).to(device) for a in (ink, known)]
    pairs = neighbor_pairs(device)
    aa, bb = [p.cpu().numpy() for p in pairs]
    mark_flat, mask_flat = ink[train].reshape(len(train), -1), known[train].reshape(len(train),-1)
    n_boundaries = int((mask_flat[:, aa] & mask_flat[:, bb] & (mark_flat[:, aa] != mark_flat[:, bb])).sum())
    if n_boundaries < 1:
        raise ValueError("No locally adjacent labelled ink/background pairs")

    resume = folder / "resume.pt"
    target_file = folder / "target_logits.npy"
    immutable = folder / "model.pt"
    history, completed, measured = [], 0, 0.0
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["sequence"] != order or saved["stamp"] != stamp:
            raise ValueError(f"Restart does not match the fixed seed and sampled crop sequence: {resume}")
        restore(saved, model, head, names)
        opt.load_state_dict(saved["optimizer"])
        completed, measured, history = saved["step"], saved["fit_seconds"], saved["history"]
        del saved

    torch.cuda.synchronize()
    tick = time.monotonic()
    milestone = 8 if args.smoke else 400
    for step in range(completed + 1, updates + 1):
        warmup = min(WARMUP, updates // 2)
        factor = (step / warmup if step <= warmup else
                  .1 + .45 * (1 + math.cos(math.pi * (step - warmup) / (updates - warmup))))
        for group, rate in zip(opt.param_groups, (HEAD_LR, LAST_LR)):
            group["lr"] = factor * rate
        ix = fit_x[step - 1]
        lab = fit_y[step - 1]
        opt.zero_grad(set_to_none=True)
        z = forward(model, head, feature[ix], grid[ix], last, kwargs, PRIMARY)
        loss = donor_loss(z, truth[lab], mask[lab], pairs, config["objective"] == "boundary")
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % milestone == 0 or step == updates:
            torch.cuda.synchronize()
            measured += time.monotonic() - tick
            logits = predict(model, head, feature, grid, last, kwargs, val_x, batch, PRIMARY)
            history.append(dict(step=step, seconds=measured, last_batch_loss=float(loss.detach()),
                                donor_validation=validation_metrics(logits, known[hold], ink[hold], owners[hold])))
            if step < updates:
                record = checkpoint(model, head, names) | {"optimizer": opt.state_dict(), "stamp": stamp,
                         "sequence": order, "step": step, "fit_seconds": measured, "history": history}
                atomic(resume, lambda f: torch.save(record, f))
                del record
            write_json(folder / "curve.json", {"job": args.job, "config": config, "curve": history})
            print("job", args.job, "step", step, "train_seconds", round(measured, 2),
                  "donor_AP", history[-1]["donor_validation"].get("pooled", {}).get("ap"), flush=True)
            tick = time.monotonic()
    frozen_end = digest_parameters(fixed)
    if frozen_start != frozen_end:
        raise RuntimeError("Unexpected change to a frozen encoder state")
    atomic(immutable, lambda f: torch.save(checkpoint(model, head, names) | {
        "stamp": stamp, "step": updates, "sequence": order, "frozen_sha256": frozen_end}, f))
    target = predict(model, head, feature, grid, last, kwargs, test_x, batch)
    if not np.isfinite(target).all():
        raise FloatingPointError("Nonfinite target logits")
    atomic(target_file, lambda f: np.save(f, target))
    result = dict(job=args.job, config=config, smoke=args.smoke, worker_sha256=stamp["worker_sha256"],
                  released=released, donor_support=donor_support,
                  donor_boundary_pairs=n_boundaries, fit_seconds=measured, curve=history,
                  target={} if args.smoke else score_target(data, rows, targets, target),
                  frozen_bytes_unchanged=True, frozen_sha256=frozen_end,
                  trained_parameters=sum(v.numel() for v in trainable.values()),
                  head_initial_sha256=initial_head, sequence_sha256=order,
                  cache=cache_info | {"identity": None},
                  model_sha256=sha256(immutable), target_logits_sha256=sha256(target_file))
    write_json(dest, result)
    resume.unlink(missing_ok=True)
    print("Completed", dest, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=int)
    p.add_argument("--describe", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--weights", type=Path, default=ROOT / "models/dinovol_foundation/teacher.pt")
    p.add_argument("--source", type=Path, default=ROOT / "models/dinovol_patch/official_ps6")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.describe is not None:
        print(json.dumps({"jobs": JOB_COUNT, "job": args.describe, **job_config(args.describe)}))
        return
    if args.job is None or args.out is None:
        p.error("--job and --out are required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    run(args)


if __name__ == "__main__":
    main()
