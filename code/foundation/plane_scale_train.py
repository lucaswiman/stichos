"""Train three fixed-depth CT encoders on identical fresh views and timed budgets."""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from plane_depth_corpus import Bank
from plane_depth_train import losses, normalize_depth, save
from plane_scale_corpus import OUT as BANK
from plane_ssl import (
    ROOT,
    PlaneEncoder,
    equalized,
    init,
    relief_target,
    topology_target,
)
from torch.nn import functional as F

OUT = ROOT / "outputs/foundation/plane_scale"
SIZES = {"small": (64, 3), "medium": (128, 6), "large": (256, 7)}
STEPS = 38400
BATCH = 32
TIMER = 90.0


def model_for(name, seed=31):
    init(seed)
    width, depth = SIZES[name]
    net = PlaneEncoder(width, depth)
    net.relief_head = copy.deepcopy(net.head)
    net.project.requires_grad_(False)  # Unused by the two pretraining targets.
    return net


def write_json(path, contents):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def batch(bank, valid, rng, size):
    raw = bank.batch(size, valid, rng)
    clean = normalize_depth(raw)
    targets = (topology_target(equalized(raw)), relief_target(clean))
    hidden = torch.rand_like(raw[:, :1]) < 0.15
    x = clean.masked_fill(hidden, 0) + 0.15 * torch.randn_like(raw)
    return x, tuple(F.avg_pool2d(t, 2) for t in targets)


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def run(args):
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    bank = Bank(args.bank)
    bank.fixed = torch.tensor([-19.2, 0.0, 19.2], device=bank.device)
    sizes = {k: SIZES[k] for k in args.sizes}
    nets = {k: model_for(k, args.seed).cuda() for k in sizes}
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=0.0004, weight_decay=0.01, fused=True)
        for k, m in nets.items()
    }
    config = {
        "sizes": sizes,
        "trained_parameters": {
            k: sum(p.numel() for p in m.parameters() if p.requires_grad)
            for k, m in nets.items()
        },
        "seed": args.seed,
        "batch": BATCH,
        "steps": args.steps,
        "tokens_per_view": 36,
        "equal_seconds": TIMER,
        "bank": str(args.bank.resolve()),
        "audit_sha256": hashlib.sha256(
            (args.bank / "audit.json").read_bytes()
        ).hexdigest(),
    }
    if args.extend_from:
        if args.extend_from.resolve().parent == folder.resolve():
            raise ValueError("Use a separate output directory for a longer run")
        config["extended_from"] = str(args.extend_from.resolve())
    config = json.loads(json.dumps(config))
    with torch.no_grad():
        init(981)
        rng = np.random.default_rng(981)
        nulls = []
        for _ in range(24):
            _, targets = batch(bank, False, rng, BATCH)
            nulls.append(
                torch.stack(
                    [
                        F.smooth_l1_loss(torch.zeros_like(t), t, beta=0.15)
                        for t in targets
                    ]
                )
            )
        null = torch.stack(nulls).mean(0)
        init(73917)
        rng = np.random.default_rng(73917)
        valid = [batch(bank, True, rng, BATCH) for _ in range(24)]
    init(args.seed + 1000)
    rng = np.random.default_rng(args.seed)
    checkpoint = folder / "resume.pt"
    start, history = 0, []
    seconds = {k: 0.0 for k in nets}
    timed_steps = {}
    source = checkpoint if checkpoint.exists() else args.extend_from
    if source is not None:
        state = torch.load(source, weights_only=False, map_location="cpu")
        if source == checkpoint and state["config"] != config:
            raise ValueError("Resume checkpoint configuration mismatch")
        if source != checkpoint:
            previous = state["config"]
            if any(
                previous[k] != config[k]
                for k in ("audit_sha256", "batch", "seed", "tokens_per_view")
            ):
                raise ValueError(
                    "Continuation must use the same corpus, batch, tokenizer and seed"
                )
            if state["step"] != previous["steps"] or args.steps <= state["step"]:
                raise ValueError("Extend from a completed shorter budget")
            if any(previous["sizes"].get(k) != config["sizes"][k] for k in sizes):
                raise ValueError("Continuation requires the original architecture")
        for k, model in nets.items():
            model.load_state_dict(state["nets"][k])
            opts[k].load_state_dict(state["opts"][k])
        rng.bit_generator.state = state["numpy"]
        torch.cuda.set_rng_state(state["cuda"])
        start, history, seconds, timed_steps = (
            state[k] for k in ("step", "history", "seconds", "timed_steps")
        )
        del state
    write_json(folder / "config.json", config)
    cumulative = {k: torch.zeros_like(null) for k in nets}
    times = []
    wall = time.monotonic()
    print(
        "start",
        start,
        "trained parameters",
        config["trained_parameters"],
        "null",
        null.tolist(),
        flush=True,
    )
    for step in range(start + 1, args.steps + 1):
        ticks = [event()]
        x, targets = batch(bank, False, rng, BATCH)
        ticks.append(event())
        for name, net in nets.items():
            opt = opts[name]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                value = losses(net, x, targets)
            (value / null).mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            cumulative[name] += value.detach()
            ticks.append(event())
        times.append(ticks)
        if step % 100 and step != args.steps:
            continue
        torch.cuda.synchronize()
        for ticks in times:
            shared = ticks[0].elapsed_time(ticks[1])
            for i, name in enumerate(nets, 1):
                seconds[name] += (shared + ticks[i].elapsed_time(ticks[i + 1])) / 1000
        times.clear()
        for name, model in nets.items():
            if name not in timed_steps and seconds[name] >= TIMER:
                timed_steps[name] = {"step": step, "seconds": seconds[name]}
                save(folder / f"{name}_timed.pt", model.state_dict())
        if step % 400 and step not in (100, args.steps):
            continue
        count = step - (history[-1]["step"] if history else 0)
        with torch.inference_mode():
            val = {
                k: torch.stack([losses(m, xx, y) for xx, y in valid]).mean(0).tolist()
                for k, m in nets.items()
            }
        row = {
            "step": step,
            "tokens": step * BATCH * 36,
            "validation": val,
            "train": {k: (s / count).tolist() for k, s in cumulative.items()},
            "seconds": dict(seconds),
        }
        history.append(row)
        for s in cumulative.values():
            s.zero_()
        write_json(
            folder / "curve.json",
            {"null": null.tolist(), "history": history, "timed_steps": timed_steps},
        )
        print(step, "wall", round(time.monotonic() - wall, 1), "val", val, flush=True)
        if step in (400, 14400, 19200, args.steps):
            for k, m in nets.items():
                save(folder / f"{k}_{step}.pt", m.state_dict())
        if step % 2400 == 0 or step in (400, args.steps):
            save(
                checkpoint,
                {
                    "config": config,
                    "step": step,
                    "nets": {k: m.state_dict() for k, m in nets.items()},
                    "opts": {k: o.state_dict() for k, o in opts.items()},
                    "numpy": rng.bit_generator.state,
                    "cuda": torch.cuda.get_rng_state(),
                    "history": history,
                    "seconds": seconds,
                    "timed_steps": timed_steps,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--bank", type=Path, default=BANK)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--sizes", choices=list(SIZES), nargs="+", default=list(SIZES))
    p.add_argument("--extend-from", type=Path)
    run(p.parse_args())
