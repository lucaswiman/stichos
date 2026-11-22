"""Fit and apply an ink readout in native Cartesian CT with no surface-normal inputs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from plane_probe import encode, probe, score
from plane_ssl import PlaneEncoder, ROOT, init, normalized, rotations, sample
from sklearn.metrics import average_precision_score, roc_auc_score
from whole_scan_data import BUCKET, DATA, SIDE, source_cube
from whole_scan_train import MODELS, OUT

PARIS = ROOT / "data/paris_transfer"
VIEWS = 12
FRAME_SEED = 815163
TRAINED = (*MODELS, *("nonzero_" + name for name in MODELS))


def frames():
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(FRAME_SEED)
        return rotations(VIEWS)


def encoder(tag, step):
    init(31)
    if tag.startswith("random_"):
        width, depth = MODELS[tag.removeprefix("random_")]
        net = PlaneEncoder(width, depth)
    elif tag == "oriented":
        checkpoint = ROOT / f"outputs/foundation/curvature_relief/seed_31/joint_{step}.pt"
        net = PlaneEncoder()
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    else:
        state = torch.load(OUT / tag / f"encoder_{step}.pt", map_location="cpu", weights_only=True)
        net = PlaneEncoder(state["width"], state["depth"])
        net.load_state_dict(state["net"])
    net.equalize = False
    net.use_error = False
    return net.cuda().eval()


@torch.inference_mode()
def extract(net, box, points, angles, omit_zero=False):
    # One raw box can supply many query positions. All coordinates here are local xyz.
    p = points.repeat_interleave(len(angles), dim=0)
    views = sample(box[None], p, angles.repeat(len(points), 1, 1), p.new_ones(len(p)), (-2., 0., 2.))
    if omit_zero:
        keep = views.amax((1, 2, 3)) > 0
        owner = torch.arange(len(points), device=views.device).repeat_interleave(len(angles))[keep]
        out = views.new_zeros(len(points), 3 * net.head.in_channels)
        if len(owner):
            parts = [encode(net, normalized(chunk)) for chunk in views[keep].split(192)]
            out.index_add_(0, owner, torch.cat(parts))
        # No observed CT in any frame gives an undefined score.
        return (out / torch.bincount(owner, minlength=len(points))[:, None]).cpu().numpy()
    parts = [encode(net, normalized(chunk)) for chunk in views.split(192)]
    return torch.cat(parts).reshape(len(points), len(angles), -1).mean(1).cpu().numpy()


def examples(tag, step):
    net = None if tag == "local_mean" else encoder(tag, step)
    angles = frames()
    raw = np.load(PARIS / "ct.npy", mmap_mode="r")
    with np.load(PARIS / "regions.npz") as r:
        points = r["points"][:, 1]  # Only the annotated center's z,y,x coordinates.
    plan = json.loads((PARIS / "plan.json").read_text())["rows"]
    splits = []
    for split in ("donor", "target"):
        values, labels, owners, blocks = [], [], [], []
        with np.load(PARIS / f"{split}_truth.npz") as truth:
            for i, known, ink in zip(truth["index"], truth["known"], truth["ink"], strict=True):
                coords = points[i]
                # A sphere bounds every rotation of this 24x24x3 input and its interpolation footprint.
                keep = known & ((coords >= 17) & (coords <= raw.shape[-1]-1-17)).all(-1)
                if not keep.any():
                    continue
                sites = coords[keep]
                if net is None:
                    ijk = np.rint(sites).astype(int)
                    f = np.array([raw[i, z-1:z+2, y-1:y+2, x-1:x+2].mean() for z, y, x in ijk])[:, None]
                else:
                    box = torch.from_numpy(np.array(raw[i])).cuda()
                    p = torch.from_numpy(sites[:, ::-1].copy()).cuda()
                    f = extract(net, box, p, angles, omit_zero=tag.startswith("nonzero_"))
                valid = np.isfinite(f).all(1)
                values.append(f[valid])
                labels.extend(ink[keep][valid])
                owners.extend([plan[i]["object"]] * int(valid.sum()))
                blocks.extend([i] * int(valid.sum()))
        splits.append((np.concatenate(values), np.array(labels), np.array(owners), np.array(blocks)))
    return splits


def metrics(labels, pred, blocks):
    mixed = [b for b in np.unique(blocks) if len(np.unique(labels[blocks == b])) == 2]
    return dict(
        sites=len(labels), positives=int(labels.sum()), blocks=len(np.unique(blocks)),
        mixed_blocks=len(mixed), average_precision=float(average_precision_score(labels, pred)),
        within_mixed_block_auc=float(np.mean([roc_auc_score(labels[blocks==b], pred[blocks==b]) for b in mixed])),
    )


def evaluate(tag, step):
    (x, y, objects, donor_blocks), (target, labels, _, blocks) = examples(tag, step)
    model = probe(x, y.astype(int), objects)
    pred = score(model, target)
    results = metrics(labels, pred, blocks)
    results.update(donor_sites=len(y), donors=np.unique(objects).tolist(), donor_validation={})
    crossval = np.empty(len(y))
    for obj in np.unique(objects):
        keep = objects != obj
        readout = probe(x[keep], y[keep].astype(int), objects[keep])
        crossval[~keep] = score(readout, x[~keep])
        results["donor_validation"][obj] = metrics(y[~keep], crossval[~keep], donor_blocks[~keep])
    dest = OUT / "native_ink"
    dest.mkdir(parents=True, exist_ok=True)
    if tag in TRAINED:
        sc, clf = model
        beta = clf.coef_[0] / sc.scale_
        bias = clf.intercept_[0] - sc.mean_ @ beta
        np.savez(dest / f"{tag}_{step}_readout.npz", weight=beta, bias=bias)
    np.savez_compressed(dest / f"{tag}_{step}_scores.npz", labels=labels, blocks=blocks, score=pred,
                        donor_labels=y, donor_blocks=donor_blocks, donor_objects=objects, crossval_score=crossval)
    (dest / f"{tag}_{step}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(tag, step, results, flush=True)


def public_scan(args):
    # Uniform coordinates over the actual archived scan shape, independent of all annotations.
    with np.load(ROOT / "data/plane_corpus" / (args.scroll + ".npz")) as d:
        source = d["volume"].item()
    local = DATA / "cache" / source / "0"
    meta = json.loads((local / ".zarray").read_text())
    rng = np.random.default_rng(args.seed)
    loc = rng.integers(meta["shape"], size=(args.count, 3))
    net, angles = encoder(args.model, args.step), frames()
    with np.load(OUT / "native_ink" / f"{args.model}_{args.step}_readout.npz") as r:
        weight, bias = r["weight"], r["bias"]
    jobs = ((local, BUCKET + source + "/0", meta, c) for c in loc)
    scores, locations, zeros = [], [], []
    site = torch.full((1, 3), SIDE//2, dtype=torch.float32, device="cuda")
    with ThreadPoolExecutor(24) as pool:
        for coord, cube in zip(loc, pool.map(source_cube, jobs), strict=True):
            omit_zero = args.model.startswith("nonzero_")
            if omit_zero and not cube.any():
                continue
            f = extract(net, torch.from_numpy(cube).cuda(), site, angles, omit_zero=omit_zero)
            if not np.isfinite(f).all():
                continue
            locations.append(coord)
            scores.append(float((f @ weight + bias)[0]))
            zeros.append(not cube.any())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, zyx=np.asarray(locations, dtype=int).reshape(-1, 3), score=scores,
                        empty_box=zeros, sampled=args.count, source=source, shape=meta["shape"],
                        seed=args.seed, frame_seed=FRAME_SEED, views=VIEWS)
    print(args.scroll, len(scores), "scored out of", args.count, "uniform queries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("tags", nargs="+", choices=(*TRAINED, "random_small", "random_large", "oriented", "local_mean"))
    e.add_argument("--step", type=int, default=19200)
    s = sub.add_parser("sample")
    s.add_argument("--scroll", required=True)
    s.add_argument("--count", type=int, default=128)
    s.add_argument("--seed", type=int, default=91831)
    s.add_argument("--model", choices=TRAINED, default="nonzero_small")
    s.add_argument("--step", type=int, default=19200)
    s.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "evaluate":
        for tag in args.tags:
            evaluate(tag, args.step)
    else:
        public_scan(args)
