"""Probe and patch frozen LetterSeg on archived adaptations and input-order controls."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptation_stress import BASE, CHOICE, REVERSED, open_winding
from ds_ocr_search import OUT, ROOT, atomic_json, centres, grid, letterseg, permutations

SIZE = 1024
FIT = ("w058", "w060")
HELDOUT = "w062"
DEGRADED = ("extend1_050", "null0_050")
K = 8
C = 0.1
RANDOM_SETS = 48


def contrast(strength):
    return strength[0] - strength[1:].mean()


@torch.inference_mode()
def read_frame(net, image, y, x, device, batch, shuffles, labels=None):
    raw = torch.tensor(image[y:y + SIZE, x:x + SIZE], device=device).float()[None, None]
    if image.dtype == np.uint8:
        raw = raw / 255
    ranked = letterseg.pages.soft_rank(F.adaptive_avg_pool2d(raw, 192))
    blocks = ranked.reshape(8, 24, 8, 24).permute(0, 2, 1, 3).reshape(64, 24, 24)
    p = torch.as_tensor(permutations(y, x)[:shuffles + 1], device=device)
    layouts = blocks[p].reshape(-1, 8, 8, 24, 24).permute(0, 1, 3, 2, 4)
    layouts = layouts.reshape(-1, 1, 192, 192)
    images = torch.stack((layouts, layouts.flip(-1)), dim=1).flatten(0, 1)
    cache = []
    hook = net.d2.register_forward_hook(lambda _module, _inputs, output: cache.append(output))
    try:
        logits = []
        for group in images.split(batch):
            logits.append(centres(net, group.contiguous(memory_format=torch.channels_last)))
    finally:
        hook.remove()
    logits = torch.cat(logits).flatten(1)
    top = logits.topk(40)
    strengths = top.values.sigmoid().mean(1).reshape(-1, 2).mean(1).cpu().numpy()
    d2 = torch.cat(cache[:2], dim=0)[:2].contiguous() if batch == 1 else cache[0][:2].contiguous()
    d2_flat = d2.flatten(2)
    locations = top.indices[:2, None].expand(-1, d2.shape[1], -1)
    feature = (d2_flat.gather(2, locations).mean(-1) - d2_flat.mean(-1)).mean(0)
    nll = (-logits[:2].sigmoid().clamp_min(1e-6).log()).mean().item()
    # Simple input-texture baseline independent of network activations.
    roughness = ((ranked.diff(dim=-2).abs().mean() + ranked.diff(dim=-1).abs().mean()) / 2).item()
    return dict(contrast=float(contrast(strengths)), strength=float(strengths[0]),
                output_nll=nll, roughness=roughness, feature=feature.cpu().numpy(),
                d2=d2.cpu(), peaks=labelled_peaks(logits[:2].reshape(2, 48, 48), d2, labels))


def labelled_peaks(logits, d2, labels):
    """Use the certainty mask to identify confidently labelled local stroke support."""
    if labels is None:
        return []
    lab, mask = labels
    if not mask.any():
        return []
    maxima = logits == F.max_pool2d(logits[:, None], 5, 1, 2)[:, 0]
    maxima &= logits.sigmoid() >= 0.5
    positions = maxima.nonzero().cpu().numpy()
    features = (d2 - d2.mean(dim=(-1, -2), keepdim=True)).cpu().numpy()
    logits = logits.cpu().numpy()
    examples = []
    radius = 40
    for view, i, j in positions:
        y, x = ((np.array((i, j)) + 0.5) * SIZE / 48).astype(int)
        if view:
            x = SIZE - 1 - x
        window = (slice(y - radius, y + radius + 1), slice(x - radius, x + radius + 1))
        visible = mask[window]
        if visible.shape != (81, 81) or visible.mean() < 0.8:
            continue
        fraction = lab[window][visible].mean()
        if fraction <= 0.02 or fraction >= 0.10:
            examples.append((int(fraction >= 0.10), logits[view, i, j], features[view, :, i, j]))
    return examples


def windings():
    for unit, arms in CHOICE.items():
        maps, valid, labels = open_winding(unit)
        yield unit, {arm: maps[arm] for arm in arms}, valid, labels
    folder = ROOT / "data/pherc0841_w00"
    origin = json.loads((folder / "maps/crop.json").read_text())["origin"]
    maps = {arm: np.load(folder / f"maps/{arm}.npy", mmap_mode="r") for arm in (BASE, REVERSED)}
    valid = np.load(folder / "valid96.npy", mmap_mode="r")
    y, x = origin
    h, w = maps[BASE].shape
    padded = np.zeros((h, w), dtype=bool)
    crop = valid[y:y + h, x:x + w]
    padded[:crop.shape[0], :crop.shape[1]] = crop > 0
    yield "PHerc0841", maps, padded, None


def row_features(record, method):
    baseline = [record["contrast"], record["strength"]]
    if method == "texture_only":
        return np.array([record["roughness"]])
    if method == "output":
        return np.array([*baseline, record["output_nll"], record["roughness"]])
    if method == "d2":
        return np.array([*baseline, *record["feature"]])
    if method == "d2_only":
        return record["feature"]
    return np.array(baseline)


def fit(records, method, units=FIT):
    # Fit paired differences, with equal and opposite copies and no intercept.
    diffs = np.stack([row_features(maps[BASE], method) - row_features(maps[arm], method)
                      for unit in units for maps in records[unit].values() for arm in DEGRADED])
    x = np.concatenate((diffs, -diffs))
    y = np.repeat((1, 0), len(diffs))
    scaler = StandardScaler(with_mean=False).fit(x)
    model = LogisticRegression(C=C, fit_intercept=False).fit(scaler.transform(x), y)
    return model.coef_[0] / scaler.scale_, model.coef_[0]


def evaluate(records):
    methods = ("score", "strength", "score_strength", "texture_only", "output", "d2_only", "d2")
    weights = {m: fit(records, m) for m in methods[2:]}
    for maps in records.values():
        for arms in maps.values():
            for record in arms.values():
                record["scores"] = {
                    "score": record["contrast"],
                    "strength": record["strength"],
                    **{m: float(row_features(record, m) @ w[0]) for m, w in weights.items()},
                }
    channel = np.argsort(np.abs(weights["d2"][1][2:]))[-K:][::-1]
    pairs = {}
    for unit in (HELDOUT, "PHerc0841"):
        maps = records[unit]
        pairs[unit] = {}
        for arm in next(iter(maps.values())):
            if arm == BASE:
                continue
            pairs[unit][arm] = {
                m: paired_summary([arms[BASE]["scores"][m] - arms[arm]["scores"][m]
                                   for arms in maps.values()]) for m in methods
            }
    return channel, pairs


def paired_summary(deltas):
    d = np.asarray(deltas)
    return dict(n=len(d), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                mean=float(d.mean()), median=float(np.median(d)))


def peak_evaluation(records):
    """Learn on w058 only; evaluate within each w060 arm to control map identity."""
    direction, _ = fit(records, "d2", ("w058",))
    direction = direction[2:]
    examples = {}
    for unit in FIT:
        examples[unit] = {arm: [] for arm in next(iter(records[unit].values()))}
        for arms in records[unit].values():
            for arm, frame in arms.items():
                examples[unit][arm].extend(frame["peaks"])
    train = [peak for peaks in examples["w058"].values() for peak in peaks]
    if len({row[0] for row in train}) < 2:
        return {"w058_train": len(train), "skipped": "empty training class"}
    def xy(rows):
        x = np.array([(confidence, float(feature @ direction)) for _, confidence, feature in rows])
        return x, np.array([label for label, _, _ in rows])

    x, y = xy(train)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=C).fit(scaler.transform(x), y)
    report = {"w058_train": len(train), "w058_supported": int(y.sum()), "w060_by_arm": {}}
    for arm, rows in examples["w060"].items():
        x, y = xy(rows)
        scores = [None, None]
        if len(np.unique(y)) == 2:
            augmented = model.decision_function(scaler.transform(x))
            scores = [float(roc_auc_score(y, p)) for p in (x[:, 0], augmented)]
        report["w060_by_arm"][arm] = dict(
            peaks=len(y), supported=int(y.sum()), confidence_auc=scores[0], augmented_auc=scores[1])
    return report


@torch.inference_mode()
def intervene(net, records, channel, device):
    """Swap raw/adapted d2 channel maps in corresponding coordinates in both directions."""
    rng = np.random.default_rng(20261122)
    pool = np.setdiff1d(np.arange(64), channel)
    controls = [rng.choice(pool, K, replace=False) for _ in range(RANDOM_SETS)]
    # Evaluate the original score's intact term. Its shuffled reference is fixed.
    # Both smoke tests (identity patch and full swap) pass through the same head.
    groups = np.stack([channel, *controls])
    fixed_grid = records[HELDOUT]
    report = {}
    for arm in next(iter(fixed_grid.values())):
        if arm == BASE:
            continue
        collect = []
        for maps in fixed_grid.values():
            raw, candidate = [maps[name]["d2"].to(device) for name in (BASE, arm)]
            candidates = torch.stack((candidate, raw))
            donors = candidates.flip(0)
            own = net.ctr(candidates.flatten(0, 1)).flatten(1).topk(40).values.sigmoid()
            own = own.mean(-1).reshape(2, 2).mean(-1)
            values = []
            for group in groups:
                variant = candidates.clone()
                variant[:, :, group] = donors[:, :, group]
                values.append(variant)
            variants = torch.stack(values)
            def head(x):
                out = net.ctr(x).flatten(1).topk(40).values.sigmoid().mean(-1)
                return out.reshape(-1, 2, 2).mean(-1)
            patched = torch.cat([head(t.flatten(0, 2)) for t in variants.split(4)])
            identity = head(candidates.flatten(0, 1))[0]
            full = head(donors.flatten(0, 1))[0]
            torch.testing.assert_close(identity, own, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(full, own.flip(0), atol=2e-6, rtol=2e-6)
            collect.append((patched - own).cpu().numpy())
        effects = np.stack(collect)
        mean = effects.mean(0)
        report[arm] = dict(
            raw_into_candidate=patch_summary(mean[:, 0]),
            candidate_into_raw=patch_summary(mean[:, 1]),
            selected_per_frame=effects[:, 0].tolist(),
        )
    return report


def patch_summary(effect):
    return dict(selected=float(effect[0]), random_median=float(np.median(effect[1:])),
                random_p05=float(np.quantile(effect[1:], 0.05)),
                random_p95=float(np.quantile(effect[1:], 0.95)),
                absolute_rank=1 + int((np.abs(effect[1:]) >= abs(effect[0])).sum()))


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    net = letterseg.LetterSeg(load=False).eval()
    net.load_state_dict(torch.load(OUT.parent / "letterseg/foldA.pt", weights_only=True, map_location="cpu"))
    net.to(device=device, memory_format=torch.channels_last)
    records = {}
    for unit, images, valid, labels in windings():
        records[unit] = {}
        for y, x in grid(valid, SIZE):
            patch_labels = None if labels is None else tuple(a[y:y + SIZE, x:x + SIZE] for a in labels)
            frames = {}
            for arm, image in images.items():
                frame = read_frame(net, image, y, x, device, args.batch, args.shuffles, patch_labels)
                if unit != HELDOUT:
                    del frame["d2"]
                frames[arm] = frame
            records[unit][f"{y},{x}"] = frames
        print(f"{unit}: {len(records[unit])} registered frames", flush=True)
    channels, pairs = evaluate(records)
    print(f"Probe evaluated; patching channels {channels.tolist()}", flush=True)
    patches = intervene(net, records, channels, device)
    rows = {unit: {yx: {arm: r["scores"] for arm, r in arms.items()} for yx, arms in frames.items()}
            for unit, frames in records.items()}
    atomic_json(OUT / "letterseg_interpret.json",
                dict(shuffles=args.shuffles, fit_units=FIT, fit_alternatives=DEGRADED,
                     patch_channels=channels.tolist(), random_channel_sets=RANDOM_SETS,
                     paired_results=pairs, peaks=peak_evaluation(records), patches=patches, frames=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--shuffles", type=int, choices=range(1, 32), default=31)
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1:
        parser.error("--batch and --threads must be positive")
    run(args)
