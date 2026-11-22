"""Fit frozen ink readouts on one shared cohort for every physical depth arm."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from plane_depth_train import ARMS, OUT, THIN, make_model, normalize_depth
from plane_joint import OUT as LEGACY
from plane_joint_probe import CACHE, PARIS_PLAN, hist_pairs, material, wins
from plane_conditional import fit, tile_values
from plane_probe import probe, score
from plane_ssl import PlaneEncoder, init
from plane_texture_control import summary
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
DEPTH_CACHE = ROOT / "data/plane_depth"
RANDOM = ("random_channels", "random_token3", "random_token11")
ARCH = {
    **{a: a for a in ARMS},
    **dict(zip(RANDOM, ("fixed3", "token3", "token11"), strict=True)),
    "token11_thin": "token3",
    "token11_clipdepth": "token11",
}
OBJECTS = ("PHerc0139", "PHerc0009B", "PHerc0500P2")
ORIGINAL_MATCHES = ((690, 2422), (120, 609), (137, 555))


def stack(path, n):
    new = DEPTH_CACHE / path.parent.name / (path.stem + ".npy")
    x = np.load(new, mmap_mode="r")
    if x.shape != (n, 11, 24, 24):
        raise ValueError(f"{new} has shape {x.shape}, expected {(n, 11, 24, 24)}")
    eligibility = new.with_name(new.stem + "_valid.npy")
    if eligibility.is_file():
        valid = np.load(eligibility)
        if valid.shape != (n,) or valid.dtype != bool:
            raise ValueError(f"Expected a boolean mask of length {n} in {eligibility}")
    else:
        valid = np.empty(n, dtype=bool)
        for i in range(0, n, 512):
            batch = x[i : i + 512]
            valid[i : i + len(batch)] = (
                np.isfinite(batch).all((1, 2, 3))
                & ((batch > 0).mean((2, 3)) >= 0.95).all(1)
            )
    return x, valid


def join(parts):
    if not parts:
        raise ValueError("No eligible data for a probe cohort")
    return tuple(np.concatenate(group) for group in zip(*parts, strict=True))


def donor_sites():
    parts, historical = [], []
    original = 0
    for path in sorted((CACHE / "rolled_donors").glob("PHerc*.npz")):
        with np.load(path) as d:
            old, label = d["x"][:, :3], d["y"]
            obj = np.full(len(label), path.stem.split("_")[0])
            x, valid = stack(path, len(old))
            parts.append((x[valid], old[valid], label[valid], obj[valid]))
            historical.append((summary(old), label, obj))
            original += len(old)
    return join(parts), probe(*join(historical)), original


def donor_pairs():
    parts = []
    offset = original = 0
    for path in sorted((CACHE / "conditional_donors").glob("PHerc*.npz")):
        with np.load(path) as d:
            pairs, tiles = material(d, path, True)
            original += len(pairs)
            x, valid = stack(path, len(d["y"]))
            keep = valid[pairs].all(1)
            if not keep.any():
                continue
            ids, inverse = np.unique(pairs[keep], return_inverse=True)
            owner = np.full(keep.sum(), path.stem.split("_")[0])
            parts.append(
                (x[ids], d["x"][ids, :3], inverse.reshape(-1, 2) + offset, tiles[keep], owner)
            )
            offset += len(ids)
    assert original == 10896
    return join(parts), original


def specimen(obj, histogram):
    directory = CACHE / ("confirmation_0139" if obj == "PHerc0139" else obj)
    parts = []
    names = ("material", "histogram")
    matches = {name: [] for name in names}
    original = dict.fromkeys(names, 0)
    sites = offset = 0
    for path in sorted(directory.glob("PHerc*.npz")):
        with np.load(path) as d:
            old, label = d["x"][:, :3], d["y"]
            sites += len(label)
            x, valid = stack(path, len(label))
            ids = np.cumsum(valid) - 1 + offset
            hist = score(histogram, summary(old))
            for name, (pairs, blocks) in zip(
                names, (material(d, path, False), hist_pairs(d, hist, path.stem)), strict=True
            ):
                original[name] += len(pairs)
                keep = valid[pairs].all(1)
                matches[name].append((ids[pairs[keep]], blocks[keep]))
            parts.append((x[valid], old[valid], label[valid]))
            offset += int(valid.sum())
    assert tuple(original.values()) == ORIGINAL_MATCHES[OBJECTS.index(obj)]
    return (*join(parts), {k: join(v) for k, v in matches.items()}), {
        "sites": sites, **original
    }


def paris4():
    plan = json.loads((PARIS_PLAN / "sites.json").read_text())["tiles"]
    excluded = {
        r["tile"]
        for r in json.loads((PARIS_PLAN / "overlap.json").read_text())["matches"]
    }
    parts = []
    original = 0
    for row in plan:
        if row["segment"][-4:] not in ("1619", "3852", "5351") or row["tile"] in excluded:
            continue
        path = CACHE / "paris_crackle" / (row["tile"] + ".npz")
        with np.load(path) as d:
            known = d["known"].reshape(3, -1, 2)[0].all(1)
            n = 2 * len(known)
            old = d["x"][:n, :3]
            original += int(known.sum())
            old = old[known.repeat(2)]
            x, valid = stack(path, len(old))
            keep = valid.reshape(-1, 2).all(1)
            sites = keep.repeat(2)
            parts.append((x[sites], old[sites], np.full(keep.sum(), f"Paris4_{row['tile']}")))
    assert original == 861
    return join(parts), original


def cohort():
    standard, histogram, original_standard = donor_sites()
    strict, original_strict = donor_pairs()
    tests, counts = {}, {}
    for obj in OBJECTS:
        tests[obj], original = specimen(obj, histogram)
        counts[obj] = {
            "original": original,
            "sites": len(tests[obj][2]),
            **{name: len(pair) for name, (pair, _) in tests[obj][3].items()},
        }
    paris, original_paris = paris4()
    counts["Paris4"] = {"original": {"hard": original_paris}, "hard": len(paris[2])}
    counts["donors"] = {
        "original": {"sites": original_standard, "pairs": original_strict},
        "sites": len(standard[2]),
        "pairs": len(strict[2]),
    }
    return standard, strict, tests, paris, counts


@torch.inference_mode()
def features(net, x, arm, device, batch_size):
    result = []
    for i in range(0, len(x), batch_size):
        p = torch.from_numpy(x[i : i + batch_size].astype("float32")).to(device)
        if arm != "legacy_joint":
            p = normalize_depth(p)
            if ARCH[arm] != "token11":
                p = p[:, THIN]
            if arm == "token11_clipdepth":
                p = p[:, (3, 3, 3, 3, 4, 5, 6, 7, 7, 7, 7)]
        views = []
        for rotation in range(4):
            f = net.features(p.rot90(rotation, (-2, -1)))
            views.append(torch.cat([
                f[:, :, 5:7, 5:7].mean((2, 3)),
                f[:, :, 3:9, 3:9].mean((2, 3)),
                f.mean((2, 3)),
            ], dim=1))
        result.append(torch.stack(views).mean(0).float().cpu().numpy())
    return np.concatenate(result)


def evaluate(encode, standard, strict, tests, paris):
    x, old, y, obj = standard
    model = probe(encode(x, old), y, obj)
    x, old, ij, t, w = strict
    raw = encode(x, old)
    diff = raw[ij[:, 0]] - raw[ij[:, 1]]
    cv = {}
    for c in (0.001, 0.01, 0.1, 1.0):
        folds = []
        for group in np.unique(w):
            train = w != group
            beta = fit(diff[train], w[train], t[train], c)
            folds.append(tile_values(diff[~train] @ beta > 0, t[~train])[1].mean())
        cv[c] = float(np.mean(folds))
    c = max(cv, key=cv.get)
    beta = fit(diff, w, t, c)
    results = {}
    for obj, (x, old, labels, matches) in tests.items():
        f = encode(x, old)
        pred = score(model, f)
        record = {
            "ap": float(average_precision_score(labels, pred)),
            "sites": len(labels),
            "positives": int(labels.sum()),
        }
        for kind, (ij, tiles) in matches.items():
            a, b = ij.T
            delta = (f[a] - f[b]) @ beta if kind == "material" else pred[a] - pred[b]
            record[kind] = {"pairs": len(ij), "tiles": wins(delta, tiles)}
        results[obj] = record
    x, old, tiles = paris
    pred = score(model, encode(x, old)).reshape(-1, 2)
    results["Paris4"] = {
        "hard": {"pairs": len(pred), "tiles": wins(pred[:, 0] - pred[:, 1], tiles)}
    }
    scaler, logit = model
    site_weights = logit.coef_[0] / scaler.scale_
    readouts = {
        "site_weights": site_weights,
        "site_bias": logit.intercept_[0] - scaler.mean_ @ site_weights,
        "material_weights": beta,
    }
    return {"specimens": results, "donor_c": c, "donor_cv": cv}, readouts


def main(args):
    base = OUT / "hidden_center" if args.hidden_center else OUT
    folder = base / f"seed_{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for step in args.steps:
        arms = RANDOM if step == 0 else (*ARMS, "legacy_joint")
        if step == 19200:
            arms = (*arms, "token11_thin", "token11_clipdepth")
        for arm in arms:
            if args.arms and arm not in args.arms:
                continue
            dest = folder / f"ink_{arm}_{step}.json"
            if dest.is_file():
                continue
            weights = "token11" if arm in ("token11_thin", "token11_clipdepth") else arm
            checkpoint = folder / f"{weights}_{step}.pt"
            if arm == "legacy_joint":
                checkpoint = LEGACY / f"seed_{args.seed}" / f"joint_{step}.pt"
            if step and not checkpoint.is_file():
                if args.available:
                    continue
                raise FileNotFoundError(checkpoint)
            jobs.append((arm, step, checkpoint, dest))
    if not jobs:
        return
    standard, strict, tests, paris, counts = cohort()
    print(json.dumps(counts), flush=True)
    for arm, step, checkpoint, dest in jobs:
        init(args.seed)
        if arm == "legacy_joint":
            net = PlaneEncoder()
        else:
            net = make_model(ARCH[arm])
        if step:
            net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        net.to(args.device).eval()

        def encode(x, old):
            batch_size = args.batch or (64 if ARCH.get(arm) == "token11" else 256)
            return features(net, old if arm == "legacy_joint" else x, arm, args.device, batch_size)

        result, readouts = evaluate(encode, standard, strict, tests, paris)
        result.update(arm=arm, step=step, seed=args.seed, cohort=counts)
        if arm in ARMS:
            head = folder / f"readout_{arm}_{step}.npz"
            part = head.with_suffix(".tmp")
            with part.open("wb") as handle:
                np.savez(handle, **readouts)
            part.replace(head)
        part = dest.with_suffix(".tmp")
        part.write_text(json.dumps(result, allow_nan=False) + "\n")
        part.replace(dest)
        print(args.seed, arm, step, result["donor_cv"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 9600, 19200], choices=(0, 9600, 19200))
    parser.add_argument("--arms", nargs="+", choices=(*ARCH, "legacy_joint"))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--available", action="store_true", help="Score available checkpoints only.")
    parser.add_argument("--hidden-center", action="store_true", help="Read and score the center-masked pretraining follow-up.")
    args = parser.parse_args()
    if args.hidden_center and args.arms is None:
        args.arms = ["token3", "token11"]
    main(args)
