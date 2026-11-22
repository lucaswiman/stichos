"""Compare two CT targets in lockstep on identical inputs with one or two active heads."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from plane_ssl import (
    ROOT,
    Bank,
    PlaneEncoder,
    equalized,
    init,
    normalized,
    relief_target,
    topology_target,
)
from torch.nn import functional as F

OUT = ROOT / "outputs/foundation/curvature_relief"
ARMS = ("curvature", "relief", "joint")
TASKS = {"curvature": (0,), "relief": (1,), "joint": (0, 1)}
BATCH = 24


def batch(bank, valid, rng):
    x = bank.batch(BATCH, valid, rng)[:, :3]
    clean = normalized(x)
    targets = (topology_target(equalized(x)), relief_target(clean))
    targets = tuple(F.avg_pool2d(t, 2) for t in targets)
    missing = torch.rand_like(clean[:, :1]) < 0.15
    noisy = torch.where(missing, 0.0, clean) + torch.randn_like(clean) * 0.15
    return noisy, targets


def losses(net, x, targets, active):
    features = net.features(x)
    heads = (net.head, net.relief_head)
    return torch.stack(
        [F.smooth_l1_loss(heads[i](features), targets[i], beta=0.15) for i in active]
    )


@torch.no_grad()
def reference(bank):
    # Fixed training-only normalization for quantities in different units.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(981)
        rng = np.random.default_rng(981)
        null = []
        for _ in range(24):
            _, y = batch(bank, False, rng)
            null.append(
                torch.stack(
                    [F.smooth_l1_loss(torch.zeros_like(t), t, beta=0.15) for t in y]
                )
            )
    return torch.stack(null).mean(0)


@torch.no_grad()
def validate(nets, bank):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(73917)
        rng = np.random.default_rng(73917)
        vals = {arm: [] for arm in ARMS}
        for _ in range(12):
            x, targets = batch(bank, True, rng)
            for arm in ARMS:
                vals[arm].append(losses(nets[arm], x, targets, TASKS[arm]))
        return {arm: torch.stack(v).mean(0).tolist() for arm, v in vals.items()}


def run(args):
    init(args.seed)
    folder = args.out / f"seed_{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    bank = Bank(args.bank, "all")
    bank.boundaries()
    net = PlaneEncoder().cuda()
    net.relief_head = copy.deepcopy(net.head)
    nets = {arm: copy.deepcopy(net) for arm in ARMS}
    opts = {
        arm: torch.optim.AdamW(m.parameters(), lr=0.0004, weight_decay=0.01)
        for arm, m in nets.items()
    }
    null = reference(bank)
    weights = {arm: 1 / null[list(TASKS[arm])] for arm in ARMS}
    history = []
    rng = np.random.default_rng(args.seed)
    last = folder / "last.pt"
    start = 0
    if last.exists():
        saved = torch.load(last, weights_only=False)
        for arm in ARMS:
            nets[arm].load_state_dict(saved["nets"][arm])
            opts[arm].load_state_dict(saved["opts"][arm])
        start, history = saved["step"], saved["history"]
        torch.cuda.set_rng_state(saved["cuda"].cpu())
        rng.bit_generator.state = saved["rng"]
    print("seed", args.seed, "null losses", null.tolist(), "start", start, flush=True)
    totals = {arm: torch.zeros(len(TASKS[arm]), device="cuda") for arm in ARMS}
    for step in range(start + 1, args.steps + 1):
        x, target = batch(bank, False, rng)
        for arm in ARMS:
            opt = opts[arm]
            opt.zero_grad(set_to_none=True)
            v = losses(nets[arm], x, target, TASKS[arm])
            (v * weights[arm]).mean().backward()
            torch.nn.utils.clip_grad_norm_(nets[arm].parameters(), 2.0)
            opt.step()
            totals[arm] += v.detach()
        if step % 400 == 0:
            row = {
                "step": step,
                "train": {a: (v / 400).tolist() for a, v in totals.items()},
                "validation": validate(nets, bank),
            }
            history.append(row)
            for v in totals.values():
                v.zero_()
            print(row, flush=True)
        if step % 2400 == 0:
            for arm, m in nets.items():
                if step in (9600, 19200):
                    torch.save(
                        {
                            k: v
                            for k, v in m.state_dict().items()
                            if not k.startswith("relief_head.")
                        },
                        folder / f"{arm}_{step}.pt",
                    )
            torch.save(
                {
                    "step": step,
                    "history": history,
                    "nets": {a: m.state_dict() for a, m in nets.items()},
                    "opts": {a: o.state_dict() for a, o in opts.items()},
                    "rng": rng.bit_generator.state,
                    "cuda": torch.cuda.get_rng_state(),
                },
                folder / "last.tmp",
            )
            (folder / "last.tmp").replace(last)
            log = folder / "curve.tmp"
            log.write_text(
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
            log.replace(folder / "curve.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--bank", type=Path, default=ROOT / "data/plane_corpus")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--steps", type=int, choices=(9600, 19200), default=19200)
    run(p.parse_args())
