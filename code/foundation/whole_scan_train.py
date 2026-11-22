"""Train the texture transformer on the complete native grid sampling frame, at random 3D angles."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from plane_joint import TASKS, batch, losses, reference
from plane_ssl import ROOT, PlaneEncoder, init, rotations, sample

OUT = ROOT / "outputs/foundation/whole_scan"
MODELS = {"small": (64, 3), "large": (128, 6)}
PER_SHARD = 2400


class WholeScan:
    def __init__(self, folder):
        self.folder = folder
        self.banks = {}
        self.exclude_empty = False
        self.possible = {}
        self.load("valid", True)

    def load(self, shard, valid=False):
        folder = self.folder / shard
        deadline = time.monotonic() + 1800
        while len(files := sorted(folder.glob("PHerc*.npz"))) < 35:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Incomplete whole-scan shard {folder}: {len(files)}/35")
            time.sleep(3)
        if len(files) != 35:
            raise ValueError(f"Unexpected acquisition count in {folder}")
        cubes, centers, shapes = [], [], []
        for p in files:
            with np.load(p) as d:
                cubes.append(d["ct"])
                centers.append(d["centers"][:, ::-1])
                shapes.append(np.broadcast_to(d["shape"][::-1], centers[-1].shape))
        assert len(set(map(len, centers))) == 1
        self.banks[valid] = tuple(
            torch.from_numpy(np.concatenate(v)).cuda() for v in (cubes, centers, shapes)
        )
        self.possible[valid] = self.banks[valid][0].flatten(1).amax(1).nonzero().flatten()
        print("loaded", shard, sum(map(len, centers)), flush=True)

    def draw(self, n, valid, rng, skip_zero_boxes=False):
        cubes, origins, shapes = self.banks[valid]
        candidates = self.possible[valid]
        count = len(candidates) if skip_zero_boxes else len(cubes)
        idx = torch.as_tensor(rng.integers(count, size=n), device="cuda")
        if skip_zero_boxes:
            idx = candidates[idx]
        # Integer anchors are uniform. Add a uniform subvoxel offset and symmetric jitter.
        # Reflect centers at the actual scan edge; the CT context beyond it is zero padded.
        anchor = origins[idx].double()
        size = shapes[idx]
        jitter = torch.rand(n, 3, device="cuda") - 0.5 + 8 * (torch.rand(n, 3, device="cuda") - 0.5)
        folded = (anchor + jitter + 0.5).remainder(2 * size)
        center = (torch.minimum(folded, 2 * size - folded) - 0.5 - anchor).float() + cubes.shape[1] // 2
        axes = rotations(n)
        spacing = torch.rand(n, device="cuda") * 0.32 + 0.91
        view = sample(cubes[idx], center, axes, spacing, (-2., 0., 2.))
        return view, axes[:, 2]

    def batch(self, n, valid, rng):
        if valid or not self.exclude_empty:
            view, self.normals = self.draw(n, valid, rng)
            self.nonempty = view.amax((1, 2, 3)) > 0
            return view
        # An all-zero storage box cannot produce a nonzero patch under any rotation.
        # At a mixed box the decision must be made on the actual interpolated planes.
        views, normals = [], []
        remaining = n
        while remaining:
            drawn, axes = self.draw(remaining, valid, rng, skip_zero_boxes=True)
            keep = drawn.amax((1, 2, 3)) > 0
            views.append(drawn[keep])
            normals.append(axes[keep])
            remaining -= len(views[-1])
        self.normals = torch.cat(normals)
        view = torch.cat(views)
        self.nonempty = view.amax((1, 2, 3)) > 0
        return view


@torch.no_grad()
def validate(net, bank):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(73917)
        rng = np.random.default_rng(73917)
        totals = torch.zeros(2, 2, device="cuda")
        counts = torch.zeros(2, device="cuda")
        for _ in range(36):
            x, target = batch(bank, True, rng)
            for i, mask in enumerate((~bank.nonempty, bank.nonempty)):
                if mask.any():
                    value = losses(net, x[mask], [t[mask] for t in target], TASKS["joint"])
                    totals[i] += value * mask.sum()
                    counts[i] += mask.sum()
        return dict(raw=(totals.sum(0) / counts.sum()).tolist(),
                    nonempty_raw=(totals[1] / counts[1]).tolist(),
                    empty_raw=(totals[0] / counts[0]).tolist(),
                    nonempty_fraction=float(counts[1] / counts.sum()))


def run(args):
    init(args.seed)
    width, depth = MODELS[args.model]
    tag = args.model if args.include_empty else "nonzero_" + args.model
    dest = args.out / tag
    dest.mkdir(parents=True, exist_ok=True)
    bank = WholeScan(args.bank)
    net = PlaneEncoder(width, depth).cuda()
    net.relief_head = copy.deepcopy(net.head)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0004, weight_decay=0.01)
    bank.load("train_000")
    # Common loss weights across both sampling policies.
    null = reference(bank)
    bank.exclude_empty = not args.include_empty
    torch.manual_seed(args.seed + 5041)
    rng = np.random.default_rng(args.seed)
    last = dest / "last.pt"
    start, history = 0, []
    if last.exists():
        state = torch.load(last, weights_only=False)
        assert (state["model"], state["seed"]) == (args.model, args.seed)
        start, history = state["step"], state["history"]
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
    print("active parameters", sum(v.numel() for k, v in net.named_parameters() if not k.startswith("project.")), flush=True)
    tally = torch.zeros(3, device="cuda")
    normals = torch.zeros(3, 3, device="cuda")
    for step in range(start + 1, args.steps + 1):
        if step > 1 and (step - 1) % PER_SHARD == 0:
            bank.load(f"train_{(step-1)//PER_SHARD:03d}")
        x, target = batch(bank, False, rng)
        opt.zero_grad(set_to_none=True)
        v = losses(net, x, target, TASKS["joint"])
        (v / null).mean().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        tally[:2] += v.detach()
        tally[2] += bank.nonempty.float().mean()
        normals += bank.normals.T @ bank.normals / len(x)
        if step % PER_SHARD == 0:
            row = dict(step=step, train=(tally[:2]/PER_SHARD).tolist(),
                       train_nonempty=float(tally[2]/PER_SHARD), normal_second_moment=(normals/PER_SHARD).tolist(),
                       validation=validate(net, bank))
            history.append(row)
            print(row, flush=True)
            tally.zero_()
            normals.zero_()
            config = dict(model=args.model, width=width, depth=depth, seed=args.seed, step=step,
                          exclude_empty=bank.exclude_empty)
            state = dict(net=net.state_dict(), optimizer=opt.state_dict(), cuda_rng=torch.cuda.get_rng_state(),
                         numpy_rng=rng.bit_generator.state, history=history, **config)
            torch.save(state, dest / "last.part")
            (dest / "last.part").replace(last)
            if step in (9600, 19200) or step == args.steps:
                torch.save(dict(net={k:v for k,v in net.state_dict().items() if not k.startswith("relief_head.")},
                                **config), dest / f"encoder_{step}.pt")
            (dest / "curve.json").write_text(json.dumps(dict(null=null.tolist(), history=history, **config), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="small")
    parser.add_argument("--include-empty", action="store_true", help="Reproduce the all-patch control.")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--steps", type=int, choices=(2400, 9600, 19200), default=19200)
    parser.add_argument("--bank", type=Path, default=ROOT / "data/whole_scan")
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args())
