"""Frozen released PS8 native and matched-resolution probes for the Paris 4 pilot."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dino_surface import normalization
from train_cubes import atomic, write_json

ROOT = Path(__file__).resolve().parents[2]
CUBE = 120
SHAPE = (15, 15, 15)
SEEDS = (417,)
KINDS = ("ps8",) + tuple(f"random{seed}" for seed in SEEDS)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def open_encoder(kind, weights, source, device):
    """Load the archived official backbone and optionally apply the released teacher."""
    sys.path.insert(0, str(source))
    from dinovol_2.model.model import DinoVitStudentTeacher

    checkpoint = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
    config = checkpoint["config"]["model"]
    if tuple(config["patch_size"]) != (8, 8, 8) or config["embed_dim"] != 864:
        raise ValueError("Expected the release PS8 model specification")
    torch.manual_seed(0 if kind == "ps8" else int(kind.removeprefix("random")))
    model = DinoVitStudentTeacher._build_backbone(config | {"grad_checkpointing": False})
    if kind == "ps8":
        model.load_state_dict({k.removeprefix("backbone."): v for k, v in checkpoint["teacher"].items()}, strict=True)
    sources = [row["volume_path"] for row in checkpoint["config"]["dataset"]["datasets"]]
    release = dict(step=int(checkpoint["step"]), sources=sources, attention=config.get("attention_mode", "dense"),
                   training_global_cube=config["global_crops_size"],
                   parameters=sum(t.numel() for t in model.parameters()))
    return model.requires_grad_(False).eval().to(device), release


def matched_coarse(x):
    """Box-average 4³ measured voxels and sample back on the same native lattice."""
    low = F.avg_pool3d(x, kernel_size=4, stride=4)
    return F.interpolate(low, size=(CUBE,) * 3, mode="trilinear", align_corners=False)


def measured_input(raw, coarse, device):
    x = torch.from_numpy(np.array(raw, dtype=np.float32))[:, None]
    if coarse:
        x = matched_coarse(x.to(device)).cpu()
    normalized = np.stack(list(normalization(x[:, 0].numpy()))).astype(np.float32, copy=False)
    return torch.from_numpy(normalized).to(device)[:, None]


@torch.inference_mode()
def sample_batch(model, raw, points_zyx, coarse, device):
    x = measured_input(raw, coarse, device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        features = model.forward_features(x, view_kind="global")["x_norm_patchtokens"]
    features = F.normalize(features.float(), dim=-1)
    features = features.reshape(len(x), *SHAPE, 864).permute(0, 4, 1, 2, 3).contiguous()
    query = torch.from_numpy(2 * (points_zyx[..., ::-1].copy() + 0.5) / CUBE - 1).to(device)
    values = F.grid_sample(features, query, mode="bilinear", padding_mode="border", align_corners=False)
    return values.permute(0, 2, 3, 4, 1).cpu().numpy()


def fit_readout(features, known, mark, objects):
    """A fixed linear probe on marked donor pixels with equal total weight per scroll."""
    binary = mark[known]
    owners = np.broadcast_to(objects[:, None, None], known.shape)[known]
    values = features[:, 1][known]
    weights = np.empty(len(values), np.float64)
    support = {}
    for name in sorted(set(owners)):
        here = owners == name
        count = int(here.sum())
        foreground = int(binary[here].sum())
        if not 0 < foreground < count:
            raise ValueError(f"Both marked donor classes needed in {name}")
        weights[here] = len(values) / (len(np.unique(owners)) * count)
        support[name] = {"pixels": count, "ink": foreground}
    readout = LogisticRegression(C=.1, max_iter=200, solver="lbfgs", random_state=0)
    readout.fit(values, binary, sample_weight=weights)
    if readout.n_iter_[0] >= readout.max_iter:
        raise RuntimeError("Fixed logistic readout did not converge")
    return readout.coef_[0].astype(np.float32), float(readout.intercept_[0]), support


def run(args):
    with (args.data / "plan.json").open() as stream:
        plan = json.load(stream)
    rows = plan["rows"]
    ct = np.load(args.data / "ct.npy", mmap_mode="r")
    with np.load(args.data / "regions.npz", allow_pickle=False) as pack:
        points = pack["points"]
        mask = pack["geometry"]
    with np.load(args.data / "donor_truth.npz", allow_pickle=False) as pack:
        ids, known, mark = (pack[name] for name in ("index", "known", "ink"))
    if (ct.shape != (len(rows), CUBE, CUBE, CUBE) or ct.dtype != np.uint8
            or points.shape != (len(rows), 3, 12, 12, 3)
            or mask.shape != points.shape[:1] + points.shape[2:4]
            or not np.all(mask[ids][known]) or not np.array_equal(ids, [i for i, r in enumerate(rows) if r["role"] == "donor"])):
        raise ValueError("Misaligned prepared cube, position, or label data")
    if any(rows[i]["object"] == "PHercParis4" for i in ids):
        raise ValueError("Target labels cannot enter the fitting cohort")
    non_donor = np.setdiff1d(np.arange(len(rows)), ids)
    weights_hash = sha256(args.weights)
    members = ("plan.json", "ct.npy", "regions.npz", "donor_truth.npz")
    data_hash = {name: sha256(args.data / name) for name in members}
    hashes = {"weights_sha256": weights_hash, "data_sha256": data_hash, "program_sha256": sha256(__file__)}
    logits, classifier, audit = {}, {}, {}
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    for kind in KINDS:
        model, release = open_encoder(kind, args.weights, args.source, device)
        for coarse in (False, True):
            name = kind + ("_coarse" if coarse else "_native")
            part = args.output / f"{name}.npz"
            record = args.output / f"{name}.json"
            if record.is_file() and part.is_file():
                state = json.loads(record.read_text())
                if state["identity"] != hashes or state["score_file_sha256"] != sha256(part):
                    raise ValueError(f"Stale or inconsistent frozen scores at {part}")
                with np.load(part, allow_pickle=False) as saved:
                    result, w, b = (saved[k] for k in ("scores", "weights", "intercept"))
            else:
                tick = time.monotonic()
                full = np.empty((len(rows), 3, 12, 12), np.float32)
                train_feats = np.concatenate([
                    sample_batch(model, ct[part_ids], points[part_ids], coarse, device)
                    for k in range(0, len(ids), args.batch) for part_ids in (ids[k:k + args.batch],)])
                donors = np.asarray([rows[i]["object"] for i in ids])
                w, b, support = fit_readout(train_feats, known, mark, donors)
                full[ids] = train_feats @ w + b
                del train_feats
                for j in range(0, len(non_donor), args.batch):
                    subset = non_donor[j:j + args.batch]
                    full[subset] = sample_batch(model, ct[subset], points[subset], coarse, device) @ w + b
                    if (j + args.batch) % 32 == 0:
                        print(name, min(j + args.batch, len(non_donor)), "/", len(non_donor), "target geometry", flush=True)
                if not np.isfinite(full).all():
                    raise ValueError(f"Invalid frozen scores in {name}")
                result = full
                atomic(part, lambda f: np.savez_compressed(f, scores=result, weights=w, intercept=b))
                state = dict(identity=hashes, score_file_sha256=sha256(part), donor_support=support,
                             feature="unit-normalized PS8 token; trilinear sample at fixed mesh point", release=release,
                             fit_depth_um=0.0, readout_C=.1, seconds=time.monotonic() - tick)
                write_json(record, state)
            logits[name] = result
            classifier[name + "_weights"] = w
            classifier[name + "_intercept"] = float(b)
            audit[name] = state
            print(name, round(state["seconds"], 1), "seconds", state["donor_support"], flush=True)
        del model
        torch.cuda.empty_cache()
        gc.collect()
    atomic(args.output / "readouts.npz", lambda f: np.savez_compressed(f, **classifier))
    atomic(args.output / "scores.npz", lambda f: np.savez_compressed(f, **logits))
    write_json(args.output / "inference.json", dict(
        **hashes, arms=audit, target_labels_opened=False, total_rows=len(rows),
        device=str(device), accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch=str(torch.__version__)
    ))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/paris_transfer")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/foundation/paris_transfer")
    p.add_argument("--weights", type=Path, default=ROOT / "models/dinovol_foundation/teacher.pt")
    p.add_argument("--source", type=Path, default=ROOT / "models/dinovol_patch/official_ps6")
    p.add_argument("--dependencies", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.dependencies:
        sys.path.insert(0, str(args.dependencies))
    torch.set_num_threads(2)
    if args.smoke:
        dev = torch.device(args.device)
        network, release = open_encoder("ps8", args.weights, args.source, dev)
        raw = np.random.default_rng(41).integers(0, 255, size=(1, CUBE, CUBE, CUBE), dtype=np.uint8)
        locations = np.broadcast_to(np.full(3, 59.5, np.float32), (1, 3, 12, 12, 3))
        for coarse in (False, True):
            t = time.monotonic()
            output = sample_batch(network, raw, locations, coarse, dev)
            print(coarse, output.shape, np.isfinite(output).all(), round(time.monotonic()-t, 2), flush=True)
        print(release, flush=True)
    else:
        run(args)


if __name__ == "__main__":
    main()
