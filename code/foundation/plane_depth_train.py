"""Controlled raw-CT pretraining with calibrated depth and explicit depth tokens."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from plane_ssl import (
    ROOT,
    PlaneEncoder,
    equalized,
    init,
    normalized,
    relief_target,
    topology_target,
)
from torch import nn
from torch.nn import functional as F

OUT = ROOT / "outputs/foundation/plane_depth"
ARMS = ("native3", "fixed3", "token3", "token11")
THIN = (3, 5, 7)
BATCH = 24


class DepthEncoder(PlaneEncoder):
    """Share the lateral tokenizer across slices and retain depth through two attention blocks."""

    def __init__(self):
        super().__init__()
        self.stem[0] = nn.Conv2d(1, 32, 5, 2, 2)

    def features(self, x):
        batch, depth, h, w = x.shape
        low = self.stem(x.reshape(batch * depth, 1, h, w))
        tokens = self.tokens(low).flatten(2).transpose(1, 2)
        offsets = x.new_tensor((-19.2, 0.0, 19.2) if depth == 3 else range(-5, 6))
        if depth == 11:
            offsets = offsets * 9.6
        elif depth != 3:
            raise ValueError(f"Expected 3 or 11 registered planes, got {depth}")
        # Physical wavelengths in microns, shared by both sample grids.
        wavelengths = torch.logspace(
            math.log10(24), math.log10(384), 32, device=x.device
        )
        phase = (2 * math.pi) * offsets[:, None] / wavelengths
        z_position = torch.cat((phase.sin(), phase.cos()), -1)
        tokens = (
            tokens.reshape(batch, depth, 36, 64)
            + self.position
            + z_position[None, :, None]
        )
        spatial = self.blocks[0](tokens.flatten(0, 1)).reshape(batch, depth, 36, 64)
        columns = spatial.transpose(1, 2).reshape(batch * 36, depth, 64)
        center = self.blocks[1](columns)[:, depth // 2].reshape(batch, 36, 64)
        center = (
            self.norm(self.blocks[2](center)).transpose(1, 2).reshape(batch, 64, 6, 6)
        )
        local = low.reshape(batch, depth, 32, 12, 12)[:, depth // 2]
        return self.mix(
            torch.cat(
                (
                    local,
                    F.interpolate(
                        center, (12, 12), mode="bilinear", align_corners=False
                    ),
                ),
                1,
            )
        )


def make_model(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    model = DepthEncoder() if arm.startswith("token") else PlaneEncoder()
    model.relief_head = copy.deepcopy(model.head)
    model.equalize = False
    model.use_error = False
    return model


def normalize_depth(x):
    thin = x[:, THIN] if x.shape[1] == 11 else x
    mean = thin.mean((1, 2, 3), keepdim=True)
    std = thin.std((1, 2, 3), keepdim=True).clamp_min(1.0)
    return ((x - mean) / std).clamp(-6, 6)


def hide_center(raw, scaled, hidden, flanks):
    # A fully hidden central plane must not contribute patch normalization statistics.
    visible = raw[:, flanks]
    mean = visible.mean((1, 2, 3), keepdim=True)
    std = visible.std((1, 2, 3), keepdim=True).clamp_min(1.0)
    blind = ((raw - mean) / std).clamp(-6, 6)
    blind[:, raw.shape[1] // 2] = 0.0
    return torch.where(hidden, blind, scaled)


def training_batch(bank, valid, rng, hide=False):
    fixed, native = bank.batch(BATCH, valid, rng, return_relative=True)
    x = normalize_depth(fixed)
    thin = x[:, THIN]
    targets = (topology_target(equalized(fixed[:, THIN])), relief_target(thin))
    targets = tuple(F.avg_pool2d(t, 2) for t in targets)
    mask = torch.rand_like(x[:, :1]) < 0.15
    noise = torch.randn_like(x) * 0.15
    native_scaled = normalized(native)
    if hide:
        hidden = torch.rand_like(x[:, :1, :1, :1]) < 0.5
        x = hide_center(fixed, x, hidden, (3, 7))
        native_scaled = hide_center(native, native_scaled, hidden, (0, 2))
    fixed = torch.where(mask, 0.0, x) + noise
    native = torch.where(mask, 0.0, native_scaled) + noise[:, THIN]
    return {
        "native3": native,
        "fixed3": fixed[:, THIN],
        "token3": fixed[:, THIN],
        "token11": fixed,
    }, targets


def losses(net, x, targets):
    f = net.features(x)
    return torch.stack(
        [
            F.smooth_l1_loss(head(f), target, beta=0.15)
            for head, target in zip((net.head, net.relief_head), targets, strict=True)
        ]
    )


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run(args):
    from plane_depth_corpus import Bank

    base = args.out / "hidden_center" if args.hide_center else args.out
    folder = base / f"seed_{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    bank = Bank(args.bank)
    # Reset initialization per arm. Each architectural control starts with identical weights.
    models = {}
    for arm in args.arms:
        init(args.seed)
        models[arm] = make_model(arm).cuda()
    opts = {
        a: torch.optim.AdamW(m.parameters(), lr=0.0004, weight_decay=0.01, fused=True)
        for a, m in models.items()
    }
    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
        torch.manual_seed(981)
        rng = np.random.default_rng(981)
        null = []
        for _ in range(24):
            _, targets = training_batch(bank, False, rng)
            null.append(
                torch.stack(
                    [
                        F.smooth_l1_loss(torch.zeros_like(t), t, beta=0.15)
                        for t in targets
                    ]
                )
            )
        null = torch.stack(null).mean(0)
        torch.manual_seed(73917)
        rng = np.random.default_rng(73917)
        valid = [training_batch(bank, True, rng, args.hide_center) for _ in range(12)]
    init(args.seed + 1000)
    rng = np.random.default_rng(args.seed)
    history = []
    start = 0
    last = folder / ("last_" + "_".join(args.arms) + ".pt")
    if last.exists():
        ck = torch.load(last, weights_only=False)
        for arm in args.arms:
            models[arm].load_state_dict(ck["models"][arm])
            opts[arm].load_state_dict(ck["optimizers"][arm])
        start, history = ck["step"], ck["history"]
        torch.cuda.set_rng_state(ck["cuda"].cpu())
        rng.bit_generator.state = ck["rng"]
    print(
        "arms",
        args.arms,
        "seed",
        args.seed,
        "start",
        start,
        "null",
        null.tolist(),
        flush=True,
    )
    totals = {arm: torch.zeros_like(null) for arm in models}
    t0 = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        x, targets = training_batch(bank, False, rng, args.hide_center)
        for arm, model in models.items():
            opts[arm].zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss = losses(model, x[arm], targets)
            (loss / null).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opts[arm].step()
            totals[arm] += loss.detach()
        if step % 400 == 0 or step == args.steps:
            with torch.no_grad():
                val = {
                    arm: torch.stack([losses(m, vx[arm], y) for vx, y in valid])
                    .mean(0)
                    .tolist()
                    for arm, m in models.items()
                }
            count = step - (history[-1]["step"] if history else 0)
            row = {
                "step": step,
                "validation": val,
                "train": {a: (v / count).tolist() for a, v in totals.items()},
            }
            history.append(row)
            for v in totals.values():
                v.zero_()
            print(
                step,
                "sec",
                round(time.monotonic() - t0, 1),
                "validation",
                val,
                flush=True,
            )
        if step % 2400 == 0 or step == args.steps:
            if step in (9600, 19200) or step == args.steps:
                for a, m in models.items():
                    save(folder / f"{a}_{step}.pt", m.state_dict())
            save(
                last,
                {
                    "step": step,
                    "history": history,
                    "models": {a: m.state_dict() for a, m in models.items()},
                    "optimizers": {a: o.state_dict() for a, o in opts.items()},
                    "cuda": torch.cuda.get_rng_state(),
                    "rng": rng.bit_generator.state,
                },
            )
            curve = folder / ("curve_" + "_".join(args.arms) + ".json")
            tmp = curve.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "seed": args.seed,
                        "batch": BATCH,
                        "null": null.tolist(),
                        "history": history,
                    },
                    indent=2,
                )
            )
            tmp.replace(curve)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--bank", type=Path, default=ROOT / "data/plane_depth_corpus")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--steps", type=int, default=19200)
    p.add_argument("--hide-center", action="store_true")
    run(p.parse_args())
