"""Resume the six original full-donor cubic checkpoints on a locked schedule."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_surface import OBJECTS, block_summary, bootstrap_ap
from train_cubes import OUT, atomic, load_transfer, write_json
from transformer_model import VolumeTransformer
from transformer_transfer import BATCH, CORE, WEIGHT_DECAY, InkHead, evaluate, ink_logits, synchronize

ARMS = ("scratch", "outpaint")
SEEDS = (0, 1, 2)
START = 400
MILESTONES = (0, 400, 3456)
WARMUP = 25
LR = 3e-5
FRESH_SEED = 60000
TOLERANCE = {"mean_absolute_logit": 0.03, "p99_absolute_logit": 0.125, "max_ap_delta": 0.005}
DATA_FILES = ("manifest.json", "train_ct.npy", "train_label.npy", "eval_ct.npy", "eval_label.npy")
DEPENDENCIES = ("transformer_model.py", "transformer_transfer.py", "train_cubes.py", "report_surface.py")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def source_paths(folder, arm, seed):
    base = folder / f"{arm}_{seed}_full_tune"
    return base.with_suffix(".pt"), base.with_suffix(".json"), base.with_name(base.name + "_scores.npy")


def result_paths(folder, arm, seed, update):
    base = folder / f"{arm}_{seed}_plus{update:04d}"
    return base.with_suffix(".pt"), base.with_suffix(".json"), base.with_name(base.name + "_scores.npy")


def keys():
    return ((arm, seed) for seed in SEEDS for arm in ARMS)


def scan(args):
    starting = {}
    for arm, seed in keys():
        weights, record, scores = source_paths(args.source, arm, seed)
        check = read(record)
        if (check["arm"], check["seed"], check["steps"], check["batch"], check["low"], check["frozen"],
                tuple(check["patch_shape"])) != (arm, seed, START, BATCH, False, False, (8, 8, 8)):
            raise ValueError(f"Unexpected starting checkpoint metadata {record}")
        starting[f"{arm}_{seed}"] = {p.name: digest(p) for p in (weights, record, scores)}
    manifest = read(args.data / "manifest.json")
    sizes = [len(manifest["train"]), sum(r["low"] for r in manifest["train"]), len(manifest["eval"])]
    if sizes != [617, 64, 288] or {r["object"] for r in manifest["train"]} != {"PHerc0814", "PHerc0009B"}:
        raise ValueError("Shared donor and evaluation manifest changed")
    return {
        "starting_checkpoints": starting, "base_updates": START, "additional_updates": list(MILESTONES),
        "batch": BATCH, "learning_rate_peak": LR, "warmup_updates": WARMUP, "lr_decay": "cosine to zero",
        "optimizer": "reset AdamW for continuation", "weight_decay": WEIGHT_DECAY,
        "gradient_clip": 1.0, "autocast": "bfloat16", "patch_shape": [8, 8, 8],
        "donor_sampling": "all 617 donor crops, batch 8 sampled uniformly with replacement; "
                          "paired fresh NumPy PCG64 sequence with seed 60000 plus model seed",
        "augmentation": "alternate horizontal flip, same parity as original at total step 400",
        "known_ink_labels": "masked BCE, label 0 unknown, label 2 ink",
        "model_seeds": list(SEEDS), "arms": list(ARMS), "dataset_sizes": sizes,
        "verification_tolerance": TOLERANCE,
        "data_sha256": {name: digest(args.data / name) for name in DATA_FILES},
        "code_sha256": {name: digest(Path(__file__).resolve().with_name(name))
                        for name in (*DEPENDENCIES, Path(__file__).name)},
    }


def make_models(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = VolumeTransformer().cuda()
    head = InkHead().cuda()
    encoder.load_state_dict(state["encoder"], strict=True)
    head.load_state_dict(state["head"], strict=True)
    return encoder, head


def compare_start(metrics, scores, original, metadata, known):
    if scores.shape != original.shape or not np.isfinite(scores).all():
        raise ValueError("Baseline inference returned invalid scores")
    abs_diff = np.abs(scores[known] - original[known])
    delta = {obj: metrics[obj]["ap"] - metadata["metrics"][obj]["ap"] for obj in OBJECTS}
    result = {
        "mean_absolute_logit": float(abs_diff.mean()), "p99_absolute_logit": float(np.quantile(abs_diff, 0.99)),
        "max_absolute_logit": float(abs_diff.max()), "exact_float_fraction": float((abs_diff == 0).mean()),
        "ap_delta": delta, "max_ap_delta": max(map(abs, delta.values())),
    }
    result["passed"] = all(result[key] <= limit for key, limit in TOLERANCE.items())
    return result


def verify(args, protocol, manifest, data):
    name = socket.gethostname().split(".")[0]
    audit = {"host": name, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
             "protocol_sha256": digest(args.dest / "protocol.json"), "cases": {}}
    known = data["eval_label"][:, CORE, CORE].cpu().numpy() != 0
    for arm, seed in keys():
        checkpoint, meta_path, saved_path = source_paths(args.source, arm, seed)
        encoder, head = make_models(checkpoint)
        metrics, scores = evaluate(encoder, head, data, manifest)
        metadata, original = read(meta_path), np.load(saved_path)
        case = compare_start(metrics, scores, original, metadata, known)
        audit["cases"][f"{arm}_{seed}"] = case
        if name == "mcr" and case["passed"]:
            _, record_path, scores_path = result_paths(args.dest, arm, seed, 0)
            margin = {"arm": arm, "seed": seed, "additional_updates": 0, "total_updates": START,
                      "initial_checkpoint_sha256": protocol["starting_checkpoints"][f"{arm}_{seed}"][checkpoint.name],
                      "protocol_sha256": audit["protocol_sha256"], "metrics": metrics,
                      "original_dgx_metrics": metadata["metrics"], "train_seconds": 0.0}
            atomic(scores_path, lambda f: np.save(f, scores))
            write_json(record_path, margin)
        print("initial verification", name, arm, seed, case, flush=True)
    audit["passed"] = all(row["passed"] for row in audit["cases"].values())
    write_json(args.dest / f"start_verification_{name}.json", audit)
    if not audit["passed"]:
        raise ValueError("Host baseline drift exceeded locked tolerances")


def learning_rate(update):
    if update <= WARMUP:
        return LR * update / WARMUP
    progress = (update - WARMUP) / (MILESTONES[-1] - WARMUP)
    return LR * (1 + math.cos(math.pi * progress)) / 2


def save_state(path, encoder, head, metadata, optimizer=None):
    state = {"encoder": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
             "head": {k: v.detach().cpu() for k, v in head.state_dict().items()}, **metadata}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    atomic(path, lambda f: torch.save(state, f))


def train_one(args, manifest, data, arm, seed):
    final = result_paths(args.dest, arm, seed, MILESTONES[-1])
    if all(path.is_file() for path in final):
        print("continuation already saved", arm, seed, flush=True)
        return
    weights, _, _ = source_paths(args.source, arm, seed)
    source_hash = digest(weights)
    protocol_hash = digest(args.dest / "protocol.json")
    selection = np.random.default_rng(FRESH_SEED + seed).integers(
        len(manifest["train"]), size=(MILESTONES[-1], BATCH), dtype=np.int64)
    selection_hash = hashlib.sha256(selection.tobytes()).hexdigest()
    ids = torch.as_tensor(selection, device="cuda")
    rates = [learning_rate(i) for i in range(1, MILESTONES[-1] + 1)]
    resume = args.dest / f"{arm}_{seed}_resume.pt"
    first_milestone = result_paths(args.dest, arm, seed, MILESTONES[1])[0]
    start_path = resume if resume.is_file() else first_milestone if first_milestone.is_file() else weights
    encoder, head = make_models(start_path)
    encoder.train()
    head.train()
    params = [*encoder.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    state = dict(arm=arm, seed=seed, source_checkpoint_sha256=source_hash,
                 protocol_sha256=protocol_hash, sequence_sha256=selection_hash)
    completed, elapsed = 0, 0.0
    if start_path != weights:
        progress = torch.load(start_path, map_location="cpu", weights_only=True)
        if any(progress.get(k) != v for k, v in state.items()):
            raise ValueError(f"Resume state does not match locked continuation {start_path}")
        opt.load_state_dict(progress["optimizer"])
        completed, elapsed = progress["additional_updates"], progress["train_seconds"]

    synchronize(ids.device)
    tick = time.monotonic()
    for j in range(completed, MILESTONES[-1]):
        update = j + 1
        opt.param_groups[0]["lr"] = rates[j]
        ct, label = data["train_ct"][ids[j]], data["train_label"][ids[j]]
        if (START + j) % 2:
            ct, label = ct.flip(-1), label.flip(-1)
        valid = label != 0
        opt.zero_grad(set_to_none=True)
        logits = ink_logits(encoder, head, ct)
        pixel_loss = F.binary_cross_entropy_with_logits(logits, (label == 2).float(), reduction="none")
        loss = (pixel_loss * valid).sum() / valid.sum().clamp_min(1)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        is_milestone = update in MILESTONES
        if is_milestone or update % 512 == 0:
            synchronize(ids.device)
            elapsed += time.monotonic() - tick
            record = dict(state, additional_updates=update, total_updates=START + update,
                          train_seconds=elapsed, learning_rate=rates[j])
            if is_milestone:
                weight_path, record_path, scores_path = result_paths(args.dest, arm, seed, update)
                metrics, scores = evaluate(encoder, head, data, manifest)
                atomic(scores_path, lambda f: np.save(f, scores))
                save_state(weight_path, encoder, head, record, optimizer=opt if update < MILESTONES[-1] else None)
                write_json(record_path, dict(record, metrics=metrics))
                encoder.train()
                head.train()
            else:
                save_state(resume, encoder, head, record, optimizer=opt)
            print("continuation", arm, seed, update, f"{elapsed:.2f}s", flush=True)
            tick = time.monotonic()
    resume.unlink(missing_ok=True)


def collect(args, protocol):
    pairs = {}
    manifest = read(args.data / "manifest.json")
    rows = manifest["eval"]
    labels = np.load(args.data / "eval_label.npy", mmap_mode="r")[:, CORE, CORE]
    audits = {host: read(args.dest / f"start_verification_{host}.json") for host in ("dgx", "mcr")}
    protocol_hash = digest(args.dest / "protocol.json")
    if not all(a["passed"] and a["protocol_sha256"] == protocol_hash for a in audits.values()):
        raise ValueError("Both start verification audits must pass on the locked protocol")
    for arm, seed in keys():
        for update in MILESTONES:
            weights_path, record_path, scores_path = result_paths(args.dest, arm, seed, update)
            entry = read(record_path)
            if entry["protocol_sha256"] != protocol_hash:
                raise ValueError(f"Interval input changed protocol {record_path}")
            if update:
                entry["output_checkpoint_sha256"] = digest(weights_path)
            entry["output_scores_sha256"] = digest(scores_path)
            scores = np.load(scores_path, mmap_mode="r")
            by_object = {}
            for obj in OBJECTS:
                hist = block_summary(scores, labels, rows, obj)
                weights = np.random.default_rng(1804).multinomial(
                    len(hist), np.full(len(hist), 1 / len(hist)), size=500)
                by_object[obj] = dict(entry["metrics"][obj], draws=bootstrap_ap(hist, weights).tolist(),
                                      blocks=len(hist))
            entry["metrics"] = by_object
            pairs[arm, seed, update] = entry

    def ap_contrast(obj, left, right):
        point, draws = [], []
        for seed in SEEDS:
            aa, au = left
            ba, bu = right
            a, b = (pairs[aa, seed, au]["metrics"][obj], pairs[ba, seed, bu]["metrics"][obj])
            point.append(a["ap"] - b["ap"])
            draws.append(np.array(a["draws"]) - np.array(b["draws"]))
        return {"delta": float(np.mean(point)), "seed_deltas": point,
                "interval": np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist()}

    by_obj = {}
    for obj in OBJECTS:
        sizes = pairs["scratch", 0, 0]["metrics"][obj]
        branch = by_obj[obj] = {k: sizes[k] for k in ("prevalence", "n", "blocks")}
        settings = branch["settings"] = {}
        for update in MILESTONES:
            setting = settings[str(update)] = {"outpaint_minus_scratch": ap_contrast(
                obj, ("outpaint", update), ("scratch", update))}
            for arm in ARMS:
                ap = [pairs[arm, seed, update]["metrics"][obj]["ap"] for seed in SEEDS]
                auc = [pairs[arm, seed, update]["metrics"][obj]["auc"] for seed in SEEDS]
                setting[arm] = {"ap": float(np.mean(ap)), "auc": float(np.mean(auc)), "seed_ap": ap,
                                "minus_start": None if not update else ap_contrast(obj, (arm, update), (arm, 0))}
    summary = {"protocol": protocol, "start_verification": audits, "results": by_obj, "cases": list(pairs.values())}
    write_json(args.report_dir / "transformer_full_schedule.json", summary)
    atomic(args.report_dir / "transformer_full_schedule.md", lambda f: f.write(report(summary).encode()))
    print("Completed full continuation report", args.report_dir, flush=True)


def contrast(value):
    if value is None:
        return "—"
    low, high = value["interval"]
    return f"{value['delta']:+.4f} [{low:+.4f}, {high:+.4f}]"


def report(summary):
    text = [
        "# Full-budget cubic transformer continuation", "",
        "Six original DGX checkpoints continued on the RTX 4060 Ti from their exact donor-fitted encoder "
        "and head weights. The two arms used identical fresh donor crop sequences within each of three seeds. "
        "AdamW state was reset once. Learning rate warmed to 3 × 10⁻⁵ across 25 updates and decayed by "
        "cosine to zero over the 3,456 additional updates. The +400 evaluation was an intermediate checkpoint.", "",
        "At a batch size of 8, 3,856 total updates over 617 donor crops yield 49.997 expected crop exposures. "
        "The original 400 updates over 64 low-budget crops yield 50.000. "
        "The held-out regions and masked certainty labels match the original evaluation.", "",
    ]
    for name, audit in summary["start_verification"].items():
        cases = list(audit["cases"].values())
        ap = max(x["max_ap_delta"] for x in cases)
        p99 = max(x["p99_absolute_logit"] for x in cases)
        text.append(f"- {name} ({audit['gpu']}) reproduced step-400 scores with maximum AP drift "
                    f"{ap:.5f} and maximum per-checkpoint 99th-percentile absolute logit difference {p99:.5f}.")
    text.extend(["", "Each arm's start refers to the original weights evaluated on mcr.local, "
                 "the same host as the two continuation checkpoints.", ""])
    for obj, branch in summary["results"].items():
        text.extend([f"## {obj}", "",
                     f"Ink prevalence {branch['prevalence']:.4f} on {branch['n']:,} pixels in {branch['blocks']} spatial blocks.", "",
                     "| Additional updates | Scratch AP | Scratch vs start [95%] | Outpaint AP | Outpaint vs start [95%] | Outpaint vs scratch [95%] |",
                     "|---:|---:|---|---:|---|---|"])
        for update in MILESTONES:
            slot = branch["settings"][str(update)]
            a, b = (slot[name] for name in ARMS)
            text.append(f"| {update:,} | {a['ap']:.4f} | {contrast(a['minus_start'])} | {b['ap']:.4f} | "
                        f"{contrast(b['minus_start'])} | {contrast(slot['outpaint_minus_scratch'])} |")
        text.append("")
    text.extend(["AP is the mean of three fixed seeds. Intervals use 500 paired bootstrap resamples of "
                 "1,024-pixel spatial blocks, with the same resamples across arms, checkpoints and seeds.",
                 "", "[Seed metrics and bootstrap samples](transformer_full_schedule.json)", ""])
    return "\n".join(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("lock", "verify", "train", "report"))
    p.add_argument("--data", type=Path, default=OUT)
    p.add_argument("--source", type=Path, default=OUT / "transformer_run")
    p.add_argument("--dest", type=Path, default=OUT / "transformer_full_schedule")
    p.add_argument("--report-dir", type=Path, default=OUT)
    args = p.parse_args()
    lock = args.dest / "protocol.json"
    if args.action == "lock":
        current = scan(args)
        if lock.exists() and read(lock) != current:
            raise ValueError("Existing protocol is locked to different inputs or code")
        write_json(lock, current)
        print("Locked", lock, digest(lock), flush=True)
        return
    protocol = read(lock)
    if args.action == "report":
        collect(args, protocol)
        return
    if scan(args) != protocol:
        raise ValueError("Data, source weights, or code changed after protocol lock")
    torch.set_float32_matmul_precision("high")
    manifest, data = load_transfer(args.data)
    if args.action == "verify":
        verify(args, protocol, manifest, data)
    elif args.action == "train":
        if not socket.gethostname().split(".")[0] == "mcr":
            raise ValueError("Continuation is assigned to the mcr GPU")
        for host in ("dgx", "mcr"):
            check = read(args.dest / f"start_verification_{host}.json")
            if (not check["passed"] or check["protocol_sha256"] != digest(lock)):
                raise ValueError(f"Baseline verification missing or stale on {host}")
        for arm, seed in keys():
            train_one(args, manifest, data, arm, seed)


if __name__ == "__main__":
    main()
