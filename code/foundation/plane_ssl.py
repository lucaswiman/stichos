"""Self-supervision on native Cartesian CT sampled along random oblique planes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/foundation/plane_ssl"
SIDE = 24
DEPTHS = (-2.0, 0.0, 2.0, 4.0, 6.0)


def init(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")


class PlaneEncoder(nn.Module):
    def __init__(self, width=64, depth=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.GroupNorm(4, 32), nn.GELU()
        )
        self.tokens = nn.Conv2d(32, width, 3, 2, 1)
        self.position = nn.Parameter(torch.zeros(1, 36, width))
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    width,
                    4,
                    width * 5 // 2,
                    dropout=0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Sequential(
            nn.Conv2d(32 + width, 48, 3, padding=1), nn.GroupNorm(6, 48), nn.GELU()
        )
        self.head = nn.Conv2d(48, 8, 1)
        self.project = nn.Conv2d(48, 32, 1)

    def features(self, x):
        low = self.stem(x)
        tok = self.tokens(low).flatten(2).transpose(1, 2)
        tok = (
            self.norm(self.blocks(tok + self.position))
            .transpose(1, 2)
            .reshape(-1, tok.shape[2], 6, 6)
        )
        return self.mix(
            torch.cat(
                (
                    low,
                    F.interpolate(tok, (12, 12), mode="bilinear", align_corners=False),
                ),
                1,
            )
        )


def rotations(n):
    a, b = torch.randn(2, n, 3, device="cuda")
    a = F.normalize(a)
    b = F.normalize(b - (a * b).sum(1, keepdim=True) * a)
    return torch.stack((a, b, torch.cross(a, b, dim=1)), 1)


def sample(raw, centers, axes, spacing, depths=DEPTHS):
    # centers and unit axes use xyz. Pack all queries for a shared cube in output depth.
    offsets = torch.arange(SIDE, device="cuda") - (SIDE - 1) / 2
    z, y, x = torch.meshgrid(
        torch.as_tensor(depths, device="cuda"), offsets, offsets, indexing="ij"
    )
    offset = torch.stack((x, y, z), -1).reshape(1, -1, 3)
    delta = torch.matmul(offset, axes) * spacing.reshape(-1, 1, 1)
    grid = 2 * (centers[:, None, :] + delta) / (raw.shape[-1] - 1) - 1
    grid = grid.reshape(len(raw), -1, SIDE, SIDE, 3)
    planes = F.grid_sample(
        raw[:, None].float(), grid, align_corners=True, padding_mode="border"
    )
    return planes.reshape(-1, len(depths), SIDE, SIDE)


def equalized(x):
    # Midranks give equal measured intensities identical outputs, including integer-valued CT.
    v = x.flatten(2).contiguous()
    order = v.sort(dim=2).values
    return (
        (
            torch.searchsorted(order, v) + torch.searchsorted(order, v, right=True)
        ).float()
        / v.shape[-1]
        - 1
    ).reshape_as(x) * 1.73


def normalized(x):
    mean = x.mean((1, 2, 3), keepdim=True)
    scale = x.std((1, 2, 3), keepdim=True).clamp_min(1.0)
    return ((x - mean) / scale).clamp(-6, 6)


class Bank:
    def __init__(self, path, scope):
        self.ids = [[], []]
        values = []
        files = sorted(path.glob("*.npz"))
        if len(files) != 35:
            raise ValueError(f"Expected 35 catalog scrolls, found {len(files)}")
        self.names = []
        for p in files:
            with np.load(p) as d:
                if scope == "fine" and d["pitch"].item() > 3:
                    continue
                ct, groups = d["ct"], d["groups"]
            self.names.append(p.stem)
            k = sum(len(a) for a in values)
            for split in [0, 1]:
                self.ids[split].append(
                    np.flatnonzero((groups % 6 == 0) == bool(split)) + k
                )
            values.append(ct)
        self.ct = torch.from_numpy(np.concatenate(values)).cuda()

    def boundaries(self):
        # Estimate sheet normals on small raw neighborhoods. Each crop contributes several possible centers.
        centers, normals = [], []
        gen = torch.Generator(device="cuda").manual_seed(851)
        for chunk in self.ct.split(48):
            x = chunk.float()
            # Keep tilt support inside each 56³ acquisition crop.
            grad = torch.stack(torch.gradient(x, dim=(3, 2, 1)), 1)[
                :, :, 20:36, 20:36, 20:36
            ]
            stride = torch.arange(-3, 4, device="cuda")
            zz, yy, xx = torch.meshgrid(stride, stride, stride, indexing="ij")
            offset = torch.stack((zz, yy, xx), -1).reshape(1, 1, -1, 3)
            candidates = torch.randint(
                3, 13, (len(x), 24, 3), generator=gen, device="cuda"
            )
            pos = candidates[:, :, None] + offset
            a, b, c = pos.unbind(-1)
            ids = torch.arange(len(x), device="cuda")[:, None, None]
            g = grad.permute(0, 2, 3, 4, 1)[ids, a, b, c]
            tensor = g.transpose(-1, -2) @ g / g.shape[-2]
            eig, vec = torch.linalg.eigh(tensor)
            strength = eig[:, :, -1] - eig[:, :, -2]
            best = strength.topk(8).indices
            ids = ids[:, :, 0]
            centers.append((candidates[ids, best].flip(-1) + 20).float())
            normals.append(vec[ids, best, :, -1])
        self.centers, self.normals = torch.cat(centers), torch.cat(normals)

    def batch(self, n, valid, rng):
        groups = self.ids[int(valid)]
        idx = [rng.choice(groups[i]) for i in rng.integers(len(groups), size=n)]
        raw = self.ct[torch.as_tensor(np.array(idx), device="cuda")]
        center = (raw.shape[-1] - 1) / 2 + torch.rand(n, 3, device="cuda") * 6 - 3
        spacing = torch.rand(n, device="cuda") * 0.32 + 0.91
        axes = rotations(n)
        if hasattr(self, "normals"):
            k = torch.randint(8, (n,), device="cuda")
            center = self.centers[idx, k]
            normal = self.normals[idx, k] * (
                torch.randint(2, (n, 1), device="cuda") * 2 - 1
            )
            t = F.normalize(torch.cross(axes[:, 0], normal, dim=1), dim=1)
            axes = torch.stack((t, torch.cross(normal, t, dim=1), normal), 1)
        return sample(raw, center, axes, spacing)


def topology_target(clean):
    mid = clean[:, 1:2]

    def avg(t, k):
        return F.avg_pool2d(F.pad(t, (k // 2,) * 4, mode="reflect"), k, stride=1)

    def shift(t, dy, dx):
        return F.pad(t, (2, 2, 2, 2), mode="reflect")[
            :, :, 2 + dy : 2 + dy + SIDE, 2 + dx : 2 + dx + SIDE
        ]

    fields = []
    for lag in (1, 2):
        t = avg(mid, 3) if lag == 2 else mid
        dxx = shift(t, 0, lag) + shift(t, 0, -lag) - 2 * t
        dyy = shift(t, lag, 0) + shift(t, -lag, 0) - 2 * t
        dxy = (
            shift(t, lag, lag)
            + shift(t, -lag, -lag)
            - shift(t, -lag, lag)
            - shift(t, lag, -lag)
        ) * 0.25
        delta = ((dxx - dyy).square() + 4 * dxy.square() + 1e-8).sqrt()
        positive = (dxx + dyy + delta) / 2
        negative = (dxx + dyy - delta) / 2
        ridge = (positive - negative.abs()).clamp_min(0)
        line = (-negative - positive.abs()).clamp_min(0)
        fields.extend(
            (
                avg(ridge, 3),
                avg(line, 3),
                avg((dxx * dyy - dxy.square()).abs().sqrt(), 5),
                avg((mid - avg(mid, 5)).abs(), 5),
            )
        )
    return torch.cat(fields, 1)


def relief_target(clean):
    mid = clean[:, 1:2]
    base = F.avg_pool2d(F.pad(mid, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    high = mid - base
    dz = mid - (clean[:, :1] + clean[:, 2:3]) * 0.5
    dx = F.pad(mid[:, :, :, 1:] - mid[:, :, :, :-1], (0, 1, 0, 0), mode="replicate")
    dy = F.pad(mid[:, :, 1:] - mid[:, :, :-1], (0, 0, 0, 1), mode="replicate")
    mean = lambda t: F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
    xx, xy, yy = mean(dx.square()), mean(dx * dy), mean(dy.square())
    minor = (
        (xx + yy) - ((xx - yy).square() + 4 * xy.square()).clamp_min(1e-8).sqrt()
    ).clamp_min(0) * 0.5
    return torch.cat(
        (
            mid,
            high,
            dz,
            mean(high.abs()),
            mean(dz.abs()),
            mean(high.clamp_min(0)),
            (xx + yy).sqrt(),
            minor.sqrt(),
        ),
        1,
    )


def loss(net, view, arm):
    x = view[:, :3]
    if arm in ("blind", "sheetblind"):
        # Source and target planes are physically separated. Exclude the center plane even from normalization.
        obs = x[:, [0, 2]]
        mu = obs.mean((1, 2, 3), keepdim=True)
        scale = obs.std((1, 2, 3), keepdim=True).clamp_min(1.0)
        x = torch.cat((obs[:, :1], (obs[:, :1] + obs[:, 1:]) * 0.5, obs[:, 1:]), 1)
        target = (view[:, 1:2] - mu) / scale
    else:
        mu = x.mean((1, 2, 3), keepdim=True)
        scale = x.std((1, 2, 3), keepdim=True).clamp_min(1.0)
        target = (view[:, 3:] - mu) / scale
    if arm == "topology":
        clean = equalized(x)
        target = topology_target(clean)
        source = (
            torch.where(
                torch.rand_like(clean[:, :1]) < 0.12, torch.zeros_like(clean), clean
            )
            + torch.randn_like(clean) * 0.1
        )
        pred = net.head(net.features(source))
        return F.smooth_l1_loss(pred, F.avg_pool2d(target, 2), beta=0.15)
    if arm == "relief":
        clean = normalized(x)
        target = relief_target(clean)
        missing = torch.rand_like(clean[:, :1]) < 0.15
        x = (
            torch.where(missing, torch.zeros_like(clean), clean)
            + torch.randn_like(clean) * 0.15
        )
        pred = net.head(net.features(x))
        return F.smooth_l1_loss(pred, F.avg_pool2d(target, 2), beta=0.15)
    if arm == "match":
        a = net.features(normalized(view[:, [1, 1, 1]]))
        sy, sx = torch.randint(4, (2,)).tolist()
        other = view[:, [3, 3, 3]].roll((6 * sy, 6 * sx), (-2, -1))
        b = net.features(normalized(other)).roll((-3 * sy, -3 * sx), (-2, -1))

        def embeddings(f):
            return F.normalize(
                F.avg_pool2d(net.project(f).float(), 3).flatten(2).transpose(1, 2),
                dim=2,
            )

        logits = embeddings(a) @ embeddings(b).transpose(1, 2) / 0.15
        labels = torch.arange(16, device="cuda").expand(len(x), -1).flatten()
        return (
            F.cross_entropy(logits.flatten(0, 1), labels)
            + F.cross_entropy(logits.transpose(1, 2).flatten(0, 1), labels)
        ) / 2
    features = net.features(normalized(x))
    pred = net.head(features).float()
    if arm == "texture":
        # Oriented semivariograms at two lags from the unseen nearest plane.
        t = target[:, :1].clamp(-5, 5)
        fields = []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for lag in (1, 3):
                h, w = dy * lag, dx * lag
                shift = F.pad(t, (3, 3, 3, 3), mode="reflect")[
                    :, :, 3 + h : 3 + h + SIDE, 3 + w : 3 + w + SIDE
                ]
                fields.append(
                    F.avg_pool2d(
                        (t - shift).abs(),
                        5,
                        stride=1,
                        padding=2,
                        count_include_pad=False,
                    )
                )
        target = torch.cat(fields, 1)
    target = F.avg_pool2d(target.clamp(-6, 6), 2)
    return F.smooth_l1_loss(pred[:, : target.shape[1]], target, beta=0.3)


def validation(net, bank, arm, batch):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
        torch.manual_seed(73917)
        rng = np.random.default_rng(73917)
        net.eval()
        value = np.mean(
            [loss(net, bank.batch(batch, True, rng), arm).item() for _ in range(12)]
        )
        net.train()
        return float(value)


def train(args):
    init(args.seed)
    bank = Bank(args.bank, args.scope)
    if args.arm in ("relief", "sheetblind", "topology"):
        bank.boundaries()
    net = PlaneEncoder().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0004, weight_decay=0.01)
    run = OUT / f"{args.arm}_{args.scope}_{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    history, start = [], 0
    if (run / "last.pt").exists():
        state = torch.load(run / "last.pt", weights_only=False)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history, start = state["history"], state["step"]
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["cpu"].cpu())
        torch.cuda.set_rng_state(state["cuda"].cpu())
    accum, t0 = [], time.monotonic()
    for step in range(start + 1, args.steps + 1):
        x = bank.batch(args.batch, False, rng)
        v = loss(net, x, args.arm)
        opt.zero_grad(set_to_none=True)
        v.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        accum.append(v.item())
        if step % 100 == 0:
            history.append(
                {
                    "step": step,
                    "train": float(np.mean(accum)),
                    "validation": validation(net, bank, args.arm, args.batch),
                }
            )
            accum.clear()
            print(args.arm, history[-1], round(time.monotonic() - t0, 1), flush=True)
            (run / "curve.json").write_text(json.dumps(history, indent=2))
            if step % 400 == 0:
                torch.save(net.state_dict(), run / f"encoder_{step}.pt")
                torch.save(
                    {
                        "step": step,
                        "net": net.state_dict(),
                        "opt": opt.state_dict(),
                        "history": history,
                        "rng": rng.bit_generator.state,
                        "cpu": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state(),
                    },
                    run / "last.tmp",
                )
                (run / "last.tmp").replace(run / "last.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "arm",
        choices=(
            "adjacent",
            "texture",
            "blind",
            "match",
            "relief",
            "sheetblind",
            "topology",
        ),
    )
    p.add_argument("--scope", choices=("all", "fine", "wide"), default="all")
    p.add_argument("--bank", type=Path, default=ROOT / "data/plane_corpus")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--batch", type=int, default=24)
    train(p.parse_args())
