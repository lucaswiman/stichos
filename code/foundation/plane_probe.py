"""Select raw CT representations on donors; evaluate locked ink scores on held-out specimens."""

import argparse
import json
import pickle

import numpy as np
import torch
from plane_ink_data import CACHE, PARIS
from plane_ssl import OUT, PlaneEncoder, equalized, init
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

MODES = ("rolled", "optical")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def arrays(mode, target=False, wide=False):
    if mode == "optical":
        a = np.load(CACHE / "optical_sites.npz")
        who = a["obj"]
        idx = np.flatnonzero(np.isin(who, [4, 5] if target else [1, 2, 6, 3]))
        return idx, a["label"][idx], who[idx], a["block"][idx]
    rows = json.loads((PARIS / "plan.json").read_text())["rows"]
    a = np.load(PARIS / ("target_truth.npz" if target else "donor_truth.npz"))
    image = a["index"]
    usable = a["known"] & np.load(CACHE / "rolled_mask.npy")[image]
    if target:
        mask = np.load(CACHE / "rolled_mask.npy")
        for offset in (1, 2):
            assert all(rows[j + offset]["pair"] == j for j in image)
            usable &= mask[image + offset]
    if wide:
        mask = np.load(CACHE / "wide_rolled_mask.npy")
        for offset in [0, 1, 2] if target else [0]:
            usable &= mask[image + offset]
    site, y, x = np.nonzero(usable)
    label = a["ink"][site, y, x]
    who = np.array([rows[j]["cohort" if target else "object"] for j in image])[site]
    return image[site] * 144 + y * 12 + x, label, who, image[site]


def load_net(tag):
    error, _, base = tag.partition("+")
    use_error = bool(base)
    if use_error:
        tag = base
    seed = int(tag.split("_")[-2]) if tag != "random" else 31
    init(seed)
    net = PlaneEncoder().cuda().eval()
    if not tag.startswith("random"):
        arm, scope, seed, step = tag.split("_")
        net.load_state_dict(
            torch.load(
                OUT / f"{arm}_{scope}_{seed}" / f"encoder_{step}.pt", weights_only=True
            )
        )
    net.equalize = tag.startswith(("topology", "randomrank"))
    net.use_error = use_error and error == "error"
    return net


def encode(net, x):
    if net.equalize:
        x = equalized(x)
    f = net.features(x)
    pieces = [
        f[:, :, 5:7, 5:7].mean((2, 3)),
        f[:, :, 3:9, 3:9].mean((2, 3)),
        f.mean((2, 3)),
    ]
    if net.use_error:
        lo, mid, hi = x.split(1, dim=1)
        side = x[:, [0, 2]]
        mu = side.mean((1, 2, 3), keepdim=True)
        sd = side.std((1, 2, 3), keepdim=True).clamp_min(0.02)
        interp = (lo + hi) / 2
        inp = ((torch.cat([lo, interp, hi], 1) - mu) / sd).clamp(-6, 6)
        estimate = net.head(net.features(inp))[:, :1]
        target = F.avg_pool2d(((mid - mu) / sd).clamp(-6, 6), 2)
        linear = target - F.avg_pool2d((interp - mu) / sd, 2)
        model_error = target - estimate
        fields = torch.cat(
            (
                linear,
                model_error,
                linear.abs(),
                model_error.abs(),
                linear.square(),
                model_error.square(),
                target,
                estimate,
            ),
            1,
        )
        for patch in (fields[:, :, 5:7, 5:7], fields[:, :, 3:9, 3:9], fields):
            pieces.extend([patch.mean((2, 3)), patch.amax((2, 3)), patch.amin((2, 3))])
    return torch.cat(pieces, 1)


def features(net, x):
    views = x.split(3, dim=1)
    return torch.cat(
        [
            torch.stack([encode(net, v.rot90(k, (-2, -1))) for k in range(4)]).mean(0)
            for v in views
        ],
        1,
    )


def input_array(mode, wide):
    base = np.load(CACHE / f"{mode}.npy", mmap_mode="r")
    if wide:
        return np.concatenate(
            (base, np.load(CACHE / f"wide_{mode}.npy", mmap_mode="r")), axis=1
        )
    return base


@torch.no_grad()
def infer(net, x, idx, head=None):
    result = []
    for j in range(0, len(idx), 256):
        q = torch.from_numpy(x[idx[j : j + 256]].astype("float32")).cuda()
        f = features(net, q)
        if head is not None:
            f = head(f)[:, 0]
        result.append(f.float().cpu().numpy())
    return np.concatenate(result)


def probe(x, y, who):
    w = np.zeros(len(y))
    for obj in np.unique(who):
        m = who == obj
        w[m] = 1 / m.sum()
    w *= len(w) / w.sum()
    sc = StandardScaler().fit(x, sample_weight=w)
    logit = LogisticRegression(C=0.01, max_iter=600).fit(
        sc.transform(x), y, sample_weight=w
    )
    return sc, logit


def score(model, f):
    sc, logit = model
    return logit.decision_function(sc.transform(f))


def develop(tag):
    path = OUT / "probes" / tag
    path.mkdir(parents=True, exist_ok=True)
    net = load_net(tag)
    result = {}
    for mode in MODES:
        wide = tag.startswith("dual+")
        x = input_array(mode, wide)
        idx, y, who, _ = arrays(mode, wide=wide)
        f = infer(net, x, idx)
        folds = np.unique(who) if mode == "rolled" else [3]
        result[mode] = {}
        for obj in folds:
            keep = who != obj
            model = probe(f[keep], y[keep], who[keep])
            v = score(model, f[~keep])
            result[mode][str(obj)] = float(average_precision_score(y[~keep], v))
        keep = np.ones(len(y), bool) if mode == "rolled" else who != 3
        model = probe(f[keep], y[keep], who[keep])
        with open(path / (mode + ".pkl"), "wb") as handle:
            pickle.dump(model, handle)
    write(path / "dev.json", result)
    print(tag, result, flush=True)


def measure(tags):
    for tag in tags:
        path = OUT / "probes" / tag
        net = load_net(tag)
        for mode in MODES:
            wide = tag.startswith("dual+")
            x = input_array(mode, wide)
            idx, _, _, _ = arrays(mode, True, wide=wide)
            with open(path / (mode + ".pkl"), "rb") as handle:
                model = pickle.load(handle)
            result = {}
            for delta in [0, 1, 2] if mode == "rolled" else [0]:
                result[str(delta)] = score(model, infer(net, x, idx + 144 * delta))
            np.savez(path / (mode + ".npz"), **result)


def supervised(mode, tag="random"):
    # Spatial validation on donor blocks chooses the scratch training duration, then refit all donors.
    path = OUT / "probes" / ("scratch" if tag == "random" else "adapt_" + tag)
    path.mkdir(parents=True, exist_ok=True)
    x = np.load(CACHE / f"{mode}.npy", mmap_mode="r")
    idx, y, who, block = arrays(mode)
    if mode == "optical":
        m = who != 3
        idx, y, who, block = (v[m] for v in (idx, y, who, block))
    blocks = np.unique(block)
    rng = np.random.default_rng(916)
    hold = np.isin(block, rng.choice(blocks, max(1, len(blocks) // 5), replace=False))

    def fit(keep, steps, validate):
        net = load_net(tag).train()
        if tag != "random":
            net.stem.requires_grad_(False)
            net.tokens.requires_grad_(False)
            net.blocks[:2].requires_grad_(False)
            net.position.requires_grad_(False)
        torch.manual_seed(8673)
        rng = np.random.default_rng(8673)
        head = nn.Linear(144, 1).cuda()
        opt = torch.optim.AdamW(
            list(net.parameters()) + list(head.parameters()), lr=0.00025
        )
        groups = [np.flatnonzero(keep & (who == s)) for s in np.unique(who)]
        trainx = torch.from_numpy(x[idx].astype("float32")).cuda()
        trainy = torch.from_numpy(y.astype("float32")).cuda()
        record = {}
        for step in range(1, steps + 1):
            ids = np.concatenate([rng.choice(g, 16) for g in groups])
            ins = trainx[ids].rot90(int(rng.integers(4)), (-2, -1))
            z = head(encode(net, ins))[:, 0]
            loss = F.binary_cross_entropy_with_logits(z, trainy[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if validate and step in (100, 300, 800, 1600, 3200, 6400):
                net.eval()
                pred = infer(net, x, idx[hold], head)
                record[step] = float(
                    np.mean(
                        [
                            average_precision_score(
                                y[hold][who[hold] == s], pred[who[hold] == s]
                            )
                            for s in np.unique(who[hold])
                            if y[hold][who[hold] == s].any()
                        ]
                    )
                )
                net.train()
        return net.eval(), head, record

    _, _, rec = fit(~hold, 6400, True)
    best = max(rec, key=rec.get)
    net, head, _ = fit(np.ones(len(y), bool), best, False)
    torch.save(
        {"net": net.state_dict(), "head": head.state_dict()}, path / (mode + ".pt")
    )
    write(path / (mode + "_fit.json"), {"best": best, "validation": rec})
    idx, _, _, _ = arrays(mode, True)
    preds = {
        str(d): infer(net, x, idx + 144 * d, head)
        for d in ([0, 1, 2] if mode == "rolled" else [0])
    }
    np.savez(path / (mode + ".npz"), **preds)
    print(path.name, mode, best, rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("develop", "measure", "scratch", "adapt"))
    p.add_argument("tags", nargs="*")
    p.add_argument("--mode", choices=MODES)
    a = p.parse_args()
    if a.action == "develop":
        for item in a.tags:
            develop(item)
    elif a.action == "measure":
        measure(a.tags)
    else:
        for mode in [a.mode] if a.mode else MODES:
            supervised(mode, a.tags[0] if a.action == "adapt" else "random")
