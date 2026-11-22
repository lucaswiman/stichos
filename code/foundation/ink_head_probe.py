"""Dense donor-only ridge probes of the weighted values of every outpainting attention head."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cubes import OUT, write_json
from transformer_alignment import SHIFTS
from transformer_model import DEPTH, DIM, HEADS, VolumeTransformer, patchify
from transformer_transfer import normalize_ct

SEEDS = (0, 1, 2)
ARMS = ("both", "random")
CORE = slice(32, 96)
TOKEN_CORE = slice(4, 12)
WIDTH = DIM // HEADS
RIDGE = .03
TOP = 3
LOOKUP = [f"L{layer}H{head}" for layer in range(DEPTH) for head in range(HEADS)]
CONTROLS = [*(f"L{layer}_all" for layer in range(DEPTH)), "all_layers", "raw_ct"]


def as_stacks(path):
    raw = np.load(path, mmap_mode="r")
    if raw.shape[1:] != (128, 128, 16) or raw.dtype != np.uint8:
        raise ValueError(f"Unexpected CT shape or dtype in {path}")
    return np.asarray(raw)


def model_for(root, arm, seed, device):
    run = root / "seen_scroll_run" / arm
    file = run / (f"outpaint_{seed}_ssl.pt" if arm == "both" else f"head_{seed}.pt")
    encoder = VolumeTransformer().eval()
    encoder.load_state_dict(torch.load(file, weights_only=True, map_location="cpu")["encoder"])
    return encoder.to(device)


@torch.inference_mode()
def extract(model, ct, indices, device, batch, central, raw_control=True):
    """The projection receives concatenated softmax(QKᵀ/√d)V for the six heads."""
    captured = {}
    handles = [block.project.register_forward_pre_hook(
        lambda module, args, layer=layer: captured.__setitem__(layer, args[0]))
        for layer, block in enumerate(model.blocks)]
    saved, saved_raw = [], []
    try:
        for start in range(0, len(indices), batch):
            ids = indices[start:start + batch]
            cubes = torch.from_numpy(ct[ids]).to(device).permute(0, 3, 1, 2).unsqueeze(1)
            normal = normalize_ct(cubes)
            captured.clear()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                model(normal)
            if len(captured) != DEPTH:
                raise RuntimeError("One or more attention projections did not expose their weighted values")
            layers = torch.stack([captured[layer].reshape(-1, 2, 16, 16, HEADS, WIDTH)
                                  for layer in range(DEPTH)], dim=1)
            if central:
                layers = layers[:, :, :, TOKEN_CORE, TOKEN_CORE]
            saved.append(layers.permute(0, 3, 4, 1, 5, 2, 6).contiguous().cpu())
            if raw_control:
                volume = patchify(normal).reshape(-1, 2, 16, 16, 512)
                if central:
                    volume = volume[:, :, TOKEN_CORE, TOKEN_CORE]
                saved_raw.append(volume.permute(0, 2, 3, 1, 4).flatten(-2).half().cpu())
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(saved), torch.cat(saved_raw) if saved_raw else None


def columns(features, raw, name):
    if name == "raw_ct":
        return raw
    if name == "all_layers":
        return features.flatten(-4)
    if name.endswith("_all"):
        return features[..., int(name[1]), :, :, :].flatten(-3)
    return features[..., int(name[1]), int(name[3]), :, :].flatten(-2)


def phases(labels):
    n, height, width = labels.shape
    return labels.reshape(n, height // 8, 8, width // 8, 8).transpose(0, 1, 3, 2, 4).reshape(
        n, height // 8, width // 8, 64)


def ridge_probes(features, raw, labels, device):
    """Fit all 64 raster phases simultaneously using complete 8×8 label tokens."""
    p = phases(labels[:, CORE, CORE])
    known = np.all(p != 0, axis=-1)
    valid = torch.from_numpy(known)
    y = torch.from_numpy((p[known] == 2).astype(np.float32)).to(device)
    y_mean = y.mean(0)
    y -= y_mean
    fits = {}
    for name in (*LOOKUP, *CONTROLS):
        x = columns(features, raw, name)[valid].to(device, dtype=torch.float32)
        bias = x.mean(0)
        x -= bias
        scale = x.square().mean(0).sqrt().clamp_min(1e-5)
        x /= scale
        gram = x.T @ x
        gram.diagonal().add_(RIDGE * len(x))
        w = torch.linalg.solve(gram, x.T @ y) / scale[:, None]
        fits[name] = (w, y_mean - bias @ w)
    return fits, int(known.sum())


def score_maps(features, raw, fit, name, device):
    w, bias = fit
    column = columns(features, raw, name)
    scores = []
    for part in column.split(32):
        value = part.to(device, dtype=torch.float32) @ w + bias
        n, height, width, _ = value.shape
        scores.append(value.reshape(n, height, width, 8, 8).permute(0, 1, 3, 2, 4).reshape(
            n, height * 8, width * 8).cpu().numpy())
    return np.concatenate(scores)


def group_metrics(scores, labels, objects, shifted):
    metrics = {}
    offsets = SHIFTS if shifted else ((0, 0),)
    for obj in np.unique(objects):
        selection = objects == obj
        local = labels[selection, CORE, CORE]
        marked = local != 0
        target = local[marked] == 2
        views, first = [], None
        for dy, dx in offsets:
            s = scores[selection, 32 + dy:96 + dy, 32 + dx:96 + dx][marked]
            if first is None:
                first = s
            views.append(float(average_precision_score(target, s)))
        metrics[str(obj)] = dict(ap=views[0], auc=float(roc_auc_score(target, first)),
                                 marks=int(marked.sum()), prevalence=float(target.mean()))
        if shifted:
            metrics[str(obj)].update(ap_by_shift=views, shifted_ap=float(np.mean(views[1:])),
                                     alignment_delta=float(views[0] - np.mean(views[1:])))
    return metrics


def rank(donor):
    # A family gets 36 chances in every seed and arm. Resolve ties by layer/head ID.
    ordered = sorted(LOOKUP, key=lambda k: (-np.mean([d["ap"] for d in donor[k].values()]), k))
    return [dict(layer=int(k[1]), head=int(k[3]), rank=i + 1,
                 selection_score=float(np.mean([m["ap"] for m in donor[k].values()])),
                 donor_ap_by_object={obj: data["ap"] for obj, data in donor[k].items()})
            for i, k in enumerate(ordered)]


def names_after_selection(ranking):
    heads = [f"L{r['layer']}H{r['head']}" for r in ranking[:TOP]]
    return [*heads, *CONTROLS]


def run(args):
    root = args.data_root
    out = root / "ink_heads"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text())
    split = json.loads((root / "seen_scroll_data/data.json").read_text())
    train, cal = (np.asarray(split[key]) for key in ("adapt_indices", "calibration_indices"))
    if len(train) != 496 or len(cal) != 121 or np.intersect1d(train, cal).size:
        raise ValueError("Expected locked 496-crop fit and 121-crop held-out donor split")
    if ({manifest["train"][i]["segment"] for i in train} &
            {manifest["train"][i]["segment"] for i in cal}):
        raise ValueError("Donor calibration and fit share a segment")
    donor_objects = np.array([r["object"] for r in manifest["train"]])
    target_objects = np.array([r["object"] for r in manifest["eval"]])
    ct = as_stacks(root / "train_ct.npy")
    labels = np.load(root / "train_label.npy", mmap_mode="r")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    bundles, selected = {}, []
    for seed in SEEDS:
        row = {"seed": seed}
        for arm in ARMS:
            model = model_for(root, arm, seed, device)
            features, raw = extract(model, ct, train, device, args.batch, central=True)
            fits, fit_tokens = ridge_probes(features, raw, labels[train], device)
            del features, raw
            features, raw = extract(model, ct, cal, device, args.batch, central=False)
            donor = {name: group_metrics(score_maps(features, raw, fit, name, device),
                                         labels[cal], donor_objects[cal], shifted=False)
                     for name, fit in fits.items()}
            del features, raw, model
            row[arm] = rank(donor)
            bundles[arm, seed] = (fits, donor)
            print(f"{seed} {arm}: {fit_tokens} fitting tokens. Donor top three {row[arm][:TOP]}", flush=True)
        selected.append(row)
        write_json(out / "ranked_ids.json", dict(rule="mean held-out AP across the two donors; top 3 per arm",
                   indexing="zero-based", fit_crops=len(train), calibration_crops=len(cal),
                   fit_complete_tokens=fit_tokens, ridge=RIDGE, seeds=selected))

    # This is the first target-label read. All selected IDs have now been written.
    target = as_stacks(root / "eval_ct.npy")
    target_labels = np.load(root / "eval_label.npy", mmap_mode="r")
    result = {}
    for row in selected:
        seed = row["seed"]
        result[str(seed)] = {}
        for arm in ARMS:
            fits, donor = bundles[arm, seed]
            model = model_for(root, arm, seed, device)
            features, raw = extract(model, target, np.arange(len(target)), device, args.batch, central=False)
            target_metrics = {}
            predictions = {}
            for name in names_after_selection(row[arm]):
                p = score_maps(features, raw, fits[name], name, device)
                target_metrics[name] = group_metrics(p, target_labels, target_objects, shifted=True)
                predictions[name] = p
            result[str(seed)][arm] = dict(donor=donor, targets=target_metrics)
            np.savez_compressed(out / f"{arm}_{seed}_selected_scores.npz", **predictions)
            print(f"{seed} {arm}: target metrics written", flush=True)
            del features, raw, model
    write_json(out / "probe_results.json", dict(results=result, shifts=SHIFTS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=12)
    run(parser.parse_args())
