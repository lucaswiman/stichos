"""Transfer probes on the shared, directly measured surface contexts."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "foundation"
CACHE = ROOT / "data" / "foundation_dino"
WEIGHTS = ROOT / "models" / "dinovol_foundation" / "teacher.pt"
MODELS = ("dino", "random417", "random812", "random1997")
SEED = 71932


def samples():
    return json.loads((OUT / "manifest.json").read_text())


def load_patch(name, split):
    return np.load(OUT / f"{split}_{name}.npy", mmap_mode="r", allow_pickle=False)


def atomic_save(path, array):
    temp = path.with_suffix(".part.npy")
    np.save(temp, array)
    temp.replace(path)


def normalization(crops):
    """Checkpoint-default robust normalization on the observed whole patch."""
    for x in crops:
        low, high = np.percentile(x, [1, 99])
        v = np.clip(x.astype(np.float32), low, high)
        mid = np.median(v)
        mad = np.median(np.abs(v - mid)) * 1.4826
        if mad <= 1e-8:
            mad = v.std() or (high - low) or 1.0
        yield (v - mid) / mad


def normalized_ct(split):
    f = CACHE / f"{split}_surface_ct.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    # The common target reader already clips at 200. Match the donor convention.
    raw = load_patch("ct", split)
    fixed = np.empty(raw.shape, dtype=np.float16)
    for i, x in enumerate(normalization(np.minimum(raw, 200))):
        fixed[i] = x
    atomic_save(f, fixed)
    return np.load(f, mmap_mode="r")


def load_backbone(kind, device):
    sys.path.insert(0, str(ROOT / "code" / "villa" / "dinovol"))
    from dinovol_2.model.model import DinoVitStudentTeacher

    p = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    torch.manual_seed(SEED if kind == "dino" else int(kind.removeprefix("random")))
    encoder = DinoVitStudentTeacher._build_backbone(p["config"]["model"])
    if kind == "dino":
        encoder.load_state_dict({k.removeprefix("backbone."): v
                                 for k, v in p["teacher"].items()}, strict=True)
    return encoder.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def extract(kinds, batch, device):
    cache = {split: normalized_ct(split) for split in ("train", "eval")}
    for kind in kinds:
        pending = [s for s in cache if not (CACHE / f"{kind}_{s}_surface.npy").exists()]
        if not pending:
            continue
        encoder = load_backbone(kind, device)
        for split in pending:
            ct = cache[split]
            start = time.monotonic()
            features = np.empty((len(ct), 16, 16, 864), dtype=np.float16)
            for off in range(0, len(ct), batch):
                measured = torch.from_numpy(np.array(ct[off:off + batch])).to(device, torch.float32)
                measured = measured.permute(0, 3, 1, 2).unsqueeze(1).contiguous()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    result = encoder.forward_features(measured, view_kind="global")["x_norm_patchtokens"]
                # The central surface sits between the two depth-token centers.
                grid = result.reshape(len(measured), 2, 16, 16, 864).float().mean(1)
                if not torch.isfinite(grid).all():
                    raise FloatingPointError("Nonfinite DINOvol features")
                features[off:off + len(measured)] = grid.cpu().numpy()
            atomic_save(CACHE / f"{kind}_{split}_surface.npy", features)
            print(f"{kind} {split}: {len(ct)} frozen CT windows in {time.monotonic() - start:.1f}s", flush=True)
        del encoder


def training_pixels(labels, manifest, cap):
    rng = np.random.default_rng(SEED)
    patch, row, col = [], [], []
    for i, item in enumerate(manifest):
        if item["object"] not in ("PHerc0814", "PHerc0009B"):
            raise ValueError(f"Unexpected donor object {item['object']}")
        rr, cc = np.where(labels[i] != 0)
        if len(rr) > cap:
            selected = rng.choice(len(rr), cap, replace=False)
            rr, cc = rr[selected], cc[selected]
        patch.append(np.full(len(rr), i, dtype=np.int32))
        row.append(rr)
        col.append(cc)
    return tuple(np.concatenate(arrays) for arrays in (patch, row, col))


def pixels_from_token_grids(grid, patch, y, x):
    # Pixel center convention for align_corners=False, with border extension.
    yk, xk = [np.clip((p + 0.5) / 8 - 0.5, 0, 15) for p in (y, x)]
    iy, ix = yk.astype(int), xk.astype(int)
    dy, dx = [(p - idx).astype(np.float32)[:, None] for p, idx in ((yk, iy), (xk, ix))]
    y1, x1 = np.minimum(iy + 1, 15), np.minimum(ix + 1, 15)
    return (grid[patch, iy, ix] * (1 - dy) * (1 - dx) +
            grid[patch, iy, x1] * (1 - dy) * dx +
            grid[patch, y1, ix] * dy * (1 - dx) +
            grid[patch, y1, x1] * dy * dx)


def train_matrix(grid, raw, indexes):
    n = len(indexes[0])
    width = sum(a.shape[-1] for a in (grid, raw) if a is not None)
    result = np.empty((n, width), dtype=np.float32)
    for lo in range(0, n, 4096):
        sl = slice(lo, lo + 4096)
        p, y, x = [a[sl] for a in indexes]
        if grid is not None:
            result[sl, :864] = pixels_from_token_grids(grid, p, y, x)
        if raw is not None:
            result[sl, -16:] = raw[p, y, x]
    return result


def fit(x, target, device):
    x = torch.from_numpy(x).to(device)
    y = torch.from_numpy(target.astype(np.float32)).to(device)
    center = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-3)
    x.sub_(center).div_(scale)
    weight = torch.zeros(x.shape[1], device=device, requires_grad=True)
    bias = torch.zeros((), device=device, requires_grad=True)
    opt = torch.optim.LBFGS((weight, bias), max_iter=55, tolerance_grad=1e-6,
                            line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        logits = x.mv(weight) + bias
        loss = F.binary_cross_entropy_with_logits(logits, y) + 0.05 * weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    weight = weight.detach() / scale
    bias = bias.detach() - center.dot(weight)
    return weight.cpu(), bias.cpu()


@torch.inference_mode()
def predict(w, b, grid, raw, core):
    n = len(grid) if grid is not None else len(raw)
    lo, hi = core
    result = np.empty((n, hi - lo, hi - lo), dtype=np.float32)
    for base in range(0, n, 32):
        out = b
        if grid is not None:
            q = torch.from_numpy(np.array(grid[base:base + 32], dtype=np.float32)) @ w[:864]
            out = out + F.interpolate(q[:, None], size=(128, 128), mode="bilinear",
                                      align_corners=False)[:, 0, lo:hi, lo:hi]
        if raw is not None:
            q = torch.from_numpy(np.array(raw[base:base + 32, lo:hi, lo:hi], dtype=np.float32))
            out = out + q @ w[-16:]
        result[base:base + len(out)] = out.sigmoid().numpy()
    return result


def score(prob, y, mask):
    selected = mask & (y != 0)
    ref = y[selected] == 2
    return dict(ap=float(average_precision_score(ref, prob[selected])),
                auc=float(roc_auc_score(ref, prob[selected])),
                n=int(selected.sum()), prevalence=float(ref.mean()))


def probe(cap, device):
    manifest = samples()
    lo, hi = manifest["eval_core"]
    labels, truth = load_patch("label", "train"), load_patch("label", "eval")[:, lo:hi, lo:hi]
    ids = training_pixels(labels, manifest["train"], cap)
    y = labels[ids] == 2
    low = np.asarray([q["low"] for q in manifest["train"]])[ids[0]]
    train_object = np.asarray([q["object"] for q in manifest["train"]])
    eval_object = np.asarray([q["object"] for q in manifest["eval"]])
    train_raw, eval_raw = [normalized_ct(split) for split in ("train", "eval")]
    rows = []
    train_info = {}
    config = [(None, True), *((name, attach_raw) for name in MODELS for attach_raw in (False, True))]
    for kind, attach_raw in config:
        train_grid = np.load(CACHE / f"{kind}_train_surface.npy", mmap_mode="r") if kind else None
        eval_grid = np.load(CACHE / f"{kind}_eval_surface.npy", mmap_mode="r") if kind else None
        name = f"{kind}+raw" if kind and attach_raw else kind or "raw"
        for fraction, keep in ((10, low), (100, np.ones(len(low), dtype=bool))):
            start = time.monotonic()
            inds = tuple(i[keep] for i in ids)
            x = train_matrix(train_grid, train_raw if attach_raw else None, inds)
            w, b = fit(x, y[keep], device)
            del x
            predicted = predict(w, b, eval_grid, eval_raw if attach_raw else None, (lo, hi))
            atomic_save(OUT / f"dino_surface_prob_{name}_{fraction}.npy", predicted)
            row = {"method": name, "donor_budget_pct": fraction}
            for obj in np.unique(eval_object):
                row[obj] = score(predicted, truth, (eval_object == obj)[:, None, None])
            row["macro_ap"] = float(np.mean([row[k]["ap"] for k in np.unique(eval_object)]))
            train_info[fraction] = {obj: dict(pixels=int(np.sum(train_object[inds[0]] == obj)),
                                             regions=len({manifest["train"][p]["segment"]
                                                          for p in np.unique(inds[0][train_object[inds[0]] == obj])}))
                                    for obj in np.unique(train_object)}
            rows.append(row)
            print(name, fraction, {k: round(v["ap"], 4) for k, v in row.items() if isinstance(v, dict)},
                  f"{time.monotonic() - start:.1f}s", flush=True)
    summary = {"train": train_info, "rows": rows, "shared_eval_core": [lo, hi],
               "sampling": f"up to {cap} marked donor pixels per selected crop",
               "architecture": "L2-regularized logistic probe, common fixed 0.05 coefficient",
               "normalization": "uint8 clip 200 then p1-p99 clipped robust median/MAD over crop",
               "context": "physically observed 16 by 128 by 128 surface-normal CT crops"}
    (OUT / "dino_surface_results.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("extract", "probe", "all"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.stage in ("extract", "all"):
        extract(MODELS, args.batch, torch.device(args.device))
    if args.stage in ("probe", "all"):
        probe(args.cap, torch.device(args.device))


if __name__ == "__main__":
    main()
