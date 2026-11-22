"""Adapt to rolled-donor ink with within-tile ranking, plus a class loss for tiles with one class."""

import argparse
from collections import defaultdict

import numpy as np
import torch
from plane_ink_data import CACHE
from plane_probe import OUT, encode, infer, load_net, write
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

STORE = CACHE / "rolled_donors"


def fit(tag, seed, freeze):
    folder = OUT / "rank" / f"{tag}_{seed}_{freeze}"
    folder.mkdir(parents=True, exist_ok=True)
    xs, ys, groups, tiles, split = [], [], [], [], []
    for idx, p in enumerate(sorted(STORE.glob("PHerc*.npz"))):
        obj = p.name.split("_")[0]
        with np.load(p) as d:
            xs.append(d["x"])
            ys.append(d["y"])
            g = d["tile"]
            groups.extend([obj] * len(g))
            tiles.extend(idx * 1000000 + g[:, 0] * 1000 + g[:, 1])
            split.extend(((g[:, 0] // 2) * 3 + (g[:, 1] // 2) * 7 + idx) % 7 == 0)
    x, y, who, tiles, hold = (
        np.concatenate(xs),
        np.concatenate(ys),
        np.array(groups),
        np.array(tiles),
        np.array(split),
    )
    width = 6 if tag.startswith("dual+") else 3
    x = x[:, :width]
    device_x = torch.from_numpy(x).cuda()
    device_y = torch.tensor(y, dtype=torch.float32, device="cuda")

    def loop(keep, n, validate):
        net = load_net(tag)
        if freeze == "partial":
            for mod in (net.stem, net.tokens, net.blocks[:2]):
                mod.requires_grad_(False)
            net.position.requires_grad_(False)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        head = nn.Linear(144 * width // 3, 1).cuda()
        groups = [np.flatnonzero(keep & (who == w)) for w in np.unique(who)]
        mixed = defaultdict(list)
        for t in np.unique(tiles[keep]):
            idx = np.flatnonzero(keep & (tiles == t))
            pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
            if len(pos) and len(neg):
                mixed[who[idx[0]]].append((pos, neg))
        if not mixed:
            raise ValueError("No mixed training neighborhoods")
        opt = torch.optim.AdamW(
            list(net.parameters()) + list(head.parameters()),
            lr=0.00018,
            weight_decay=0.015,
        )
        record = {}
        for step in range(1, n + 1):
            net.train()
            pairs = [
                mixed[w][j]
                for w in sorted(mixed)
                for j in rng.integers(len(mixed[w]), size=5)
            ]
            pos = np.array([rng.choice(m[0]) for m in pairs])
            neg = np.array([rng.choice(m[1]) for m in pairs])
            ii = np.concatenate([pos, neg, *[rng.choice(g, 8) for g in groups]])
            k = int(rng.integers(4))
            a = device_x[ii].float().rot90(k, (-2, -1))
            if rng.random() < 0.5:
                a = a.flip((-1,))
            z = head(torch.cat([encode(net, v) for v in a.split(3, dim=1)], 1))[:, 0]
            rank = F.softplus(z[len(pos) : 2 * len(pos)] - z[: len(pos)]).mean()
            cost = 0.5 * rank + F.binary_cross_entropy_with_logits(z, device_y[ii])
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
            if validate and step in (100, 400, 1200, 3200, 6400):
                net.eval()
                pred = infer(net, x, np.flatnonzero(hold), head)
                vals = [
                    average_precision_score(
                        y[hold][who[hold] == w], pred[who[hold] == w]
                    )
                    for w in np.unique(who)
                ]
                record[step] = float(np.mean(vals))
        return net.eval(), head, record

    _, _, record = loop(~hold, 6400, True)
    step = max(record, key=record.get)
    net, head, _ = loop(np.ones(len(y), bool), step, False)
    torch.save(
        {"net": net.state_dict(), "head": head.state_dict()}, folder / "model.pt"
    )
    write(
        folder / "val.json", {"step": step, "curve": record, "training_sites": len(y)}
    )
    print(folder.name, step, record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--freeze", choices=("full", "partial"), default="partial")
    a = p.parse_args()
    fit(a.tag, a.seed, a.freeze)
