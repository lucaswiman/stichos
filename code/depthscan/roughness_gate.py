"""Calibrate a roughness veto and test it on held-out archived ink maps."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptation_stress import crop_to_map
from ds_ocr_search import OUT, ROOT, atomic_json, centres, grid, letterseg, permutations
from letterseg_interpret import FIT, SIZE, windings


BASE = "argus"
REV = "argus_rev"
DEGRADED = ("extend1_050", "null0_050")
SHUFFLES = 7
W062 = ("extend1_050", "extend1_100", "extend1_150", "extend1_150_rev",
        "null0_050", "null0_150", "null0_150_rev", "reinforce1_150", "reinforce1_150_rev",
        "lr4extend0_050", "lr4extend0_100", "lr4extend0_150", "lr4extend0_150_rev",
        "lr4null0_150", "lr4null0_150_rev", "lr4reinforce0_150", "lr4reinforce0_150_rev")
LABEL_ARMS = ("lr4extend0_050", "lr4extend0_100", "lr4extend0_150",
              "lr4null0_150", "lr4reinforce0_150", "reinforce1_150")
NUISANCE = ("affine", "gamma_0.5", "gamma_2", "blur_2px", "blur_4px",
            "blur_8px", "down_up_2x", "down_up_4x", "bilinear_192", "working_blur_0.8px", "zoom_4over3")


def source(unit):
    if unit == "PHerc0841":
        return ROOT / "data/pherc0841_w00/maps"
    if unit == "w062":
        return ROOT / "data/pherc1447_w062/maps"
    return ROOT / f"data/pherc1447_ymn_{unit}/maps"


def arms_for(unit):
    base = (BASE, REV, "tequila", "ink9um")
    if unit == "w062":
        return (*base, *W062, "pchc", "pchc_rev", "pcextend_150", "pcextend_150_rev")
    if unit == "PHerc0841":
        return (*base, "argus256_fine_up", "argus256_fine_down")
    return (*base, *DEGRADED, *LABEL_ARMS)


def transform(raw, method):
    if method == "affine":
        return 0.6 * raw + 0.15
    if method.startswith("gamma"):
        return raw.clip(0, 1) ** float(method.split("_")[1])
    if method.startswith("blur"):
        sigma = int(method.split("_")[1][:-2])
        return cv2.GaussianBlur(raw, (0, 0), sigma)
    if method == "zoom_4over3":
        margin = SIZE // 8
        return cv2.resize(raw[margin:-margin, margin:-margin], (SIZE, SIZE),
                          interpolation=cv2.INTER_LINEAR)
    if method.startswith("down_up"):
        factor = int(method.split("_")[-1][:-1])
        down = cv2.resize(raw, (SIZE // factor, SIZE // factor), interpolation=cv2.INTER_AREA)
        return cv2.resize(down, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return raw


@torch.inference_mode()
def measure(net, raw, permutations_, method="none"):
    array = torch.from_numpy(transform(raw, method))[None, None]
    if method == "bilinear_192":
        small = F.interpolate(array, size=192, mode="bilinear", antialias=True, align_corners=False)
    else:
        small = F.adaptive_avg_pool2d(array, 192)
    if method == "working_blur_0.8px":
        small = torch.from_numpy(cv2.GaussianBlur(small[0, 0].numpy(), (0, 0), 0.8))[None, None]
    ranked = letterseg.pages.soft_rank(small)
    roughness = (ranked.diff(dim=-1).abs().mean() + ranked.diff(dim=-2).abs().mean()) / 2
    blocks = ranked.reshape(8, 24, 8, 24).permute(0, 2, 1, 3).reshape(64, 24, 24)
    p = torch.from_numpy(permutations_[:SHUFFLES + 1])
    images = blocks[p].reshape(-1, 8, 8, 24, 24).permute(0, 1, 3, 2, 4).reshape(-1, 1, 192, 192)
    images = torch.cat((images, images.flip(-1))).contiguous(memory_format=torch.channels_last)
    strength = centres(net, images).flatten(1).topk(40).values.sigmoid().mean(1).reshape(2, -1).mean(0)
    return dict(rough=float(roughness), ocr=float(strength[0] - strength[1:].mean()))


def choose_cut(positives, negatives, key, directions=(1, -1)):
    """Maximize balanced accuracy on the calibration windings with fixed tie-breaking."""
    yes = np.array([r[key] for r in positives])
    no = np.array([r[key] for r in negatives])
    pooled = np.unique(np.concatenate((yes, no)))
    thresholds = (pooled[:-1] + pooled[1:]) / 2
    strength = []
    for direction in directions:
        for t in thresholds:
            tpr = (direction * (yes - t) >= 0).mean()
            tnr = (direction * (no - t) < 0).mean()
            strength.append((float((tpr + tnr) / 2), float(tnr), direction, float(t)))
    accuracy, _, direction, threshold = max(strength)
    return dict(threshold=threshold, direction=direction, balanced_accuracy=accuracy)


def predict(row, gates):
    passes = {key: spec["direction"] * (row[key] - spec["threshold"]) >= 0
              for key, spec in gates.items()}
    passes["both"] = passes["rough"] and passes["ocr"]
    return passes


def calibrate(records, units=FIT):
    rows = [arms for unit in units for arms in records[unit].values()]
    return {
        "rough": choose_cut([r[BASE] for r in rows], [r[a] for r in rows for a in DEGRADED], "rough"),
        "ocr": choose_cut([r[BASE] for r in rows], [r[REV] for r in rows], "ocr", directions=(1,)),
    }


def rates(rows):
    return {method: int(sum(row["pass"][method] for row in rows)) for method in ("ocr", "rough", "both")}


def wilson(successes, n):
    """Frame-binomial interval, descriptive for spatially correlated frames."""
    if n == 0:
        return None
    z = 1.959963984540054
    observed = successes / n
    midpoint = (observed + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    halfwidth = z * np.sqrt((observed * (1 - observed) + z ** 2 / (4 * n)) / n) / (1 + z ** 2 / n)
    return [float(max(0, midpoint - halfwidth)), float(min(1, midpoint + halfwidth))]


def report_summary(records):
    output = {}
    for unit, frames in records.items():
        output[unit] = {}
        for arm in next(iter(frames.values())):
            rows = [frame[arm] for frame in frames.values()]
            raw = [frame[BASE] for frame in frames.values()]
            promising = [(r, b) for r, b in zip(rows, raw) if r["pass"]["ocr"]]
            hard = [r for r, b in promising if r["ocr"] >= b["ocr"]]
            close = [r for r, b in promising if abs(r["ocr"] - b["ocr"]) <= 0.03]
            counts = rates(rows)
            summary = dict(n=len(rows), passes=counts,
                           frame_wilson95={key: wilson(n, len(rows)) for key, n in counts.items()},
                           hard_n=len(hard),
                           hard_pass=rates(hard)["both"], close_n=len(close),
                           close_pass=rates(close)["both"],
                           rough_median=float(np.median([r["rough"] for r in rows])),
                           ocr_mean=float(np.mean([r["ocr"] for r in rows])))
            output[unit][arm] = summary
    return output


def label_metrics(records):
    result = {}
    for unit in (*FIT, "PHerc0841"):
        if unit in FIT:
            gates = calibrate(records, tuple(name for name in FIT if name != unit))
        else:
            gates = calibrate(records)
        per_arm = {}
        for frames in records[unit].values():
            for arm, row in frames.items():
                if "ap" in row:
                    per_arm.setdefault(arm, []).append((row, frames[BASE]))
        result[unit] = {"gates": gates, "arms": {}}
        for arm, pairs in per_arm.items():
            good = [r for r, _ in pairs if r["ap"] >= 0.6]
            degraded = [r for r, b in pairs if r["ap"] <= b["ap"] - 0.05]
            result[unit]["arms"][arm] = dict(
                labelled_frames=len(pairs), mean_ap=float(np.mean([r["ap"] for r, _ in pairs])),
                good_n=len(good), good_pass=rates([{"pass": predict(r, gates)} for r in good]),
                degraded_n=len(degraded), degraded_pass=rates([{"pass": predict(r, gates)} for r in degraded]))
    return result


def raw_crop(array, y, x):
    patch = np.array(array[y:y + SIZE, x:x + SIZE], dtype=np.float32)
    return patch / 255 if array.dtype == np.uint8 else patch


def load_model(threads):
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    net = letterseg.LetterSeg(load=False).eval()
    net.load_state_dict(torch.load(OUT.parent / "letterseg/foldA.pt", weights_only=True, map_location="cpu"))
    return net.to(memory_format=torch.channels_last)


def compute(args):
    net = load_model(args.threads)
    records, nuisance = {}, {}
    for unit, _, valid, labels in windings():
        folder = source(unit)
        arrays = {arm: np.load(folder / f"{arm}.npy", mmap_mode="r") for arm in arms_for(unit)}
        if unit == "PHerc0841":
            origin = json.loads((folder / "crop.json").read_text())["origin"]
            labels = tuple(crop_to_map(np.load(folder.parent / f"{name}96.npy", mmap_mode="r"),
                                      origin, arrays[BASE].shape) > 0.5 for name in ("lab", "mask"))
        records[unit], nuisance[unit] = {}, {}
        positions = grid(valid, SIZE)
        for i, (y, x) in enumerate(positions):
            key = f"{y},{x}"
            p = permutations(y, x)
            arms = {}
            mask = None
            if labels is not None:
                lab, mask = [a[y:y + SIZE, x:x + SIZE] for a in labels]
                target = lab[mask]
                if mask.sum() < 10486 or min(int(target.sum()), int((~target).sum())) < 256:
                    mask = None
            for arm, image in arrays.items():
                raw = raw_crop(image, y, x)
                row = measure(net, raw, p)
                if mask is not None:
                    row["ap"] = float(average_precision_score(target, raw[mask]))
                    row["auc"] = float(roc_auc_score(target, raw[mask]))
                arms[arm] = row
            records[unit][key] = arms
            if unit in ("w062", "PHerc0841") and i % 3 == 0:
                checks = (BASE, "extend1_150_rev") if unit == "w062" else (BASE,)
                nuisance[unit][key] = {
                    arm: {change: measure(net, raw_crop(arrays[arm], y, x), p, change)
                          for change in NUISANCE} for arm in checks}
            if i % 5 == 0:
                print(f"{unit}: {i + 1}/{len(positions)}", flush=True)
    return records, nuisance


def run(args):
    records, nuisance = compute(args)
    gates = calibrate(records)
    for frames in records.values():
        for arms in frames.values():
            for row in arms.values():
                row["pass"] = predict(row, gates)
    altered = {}
    for unit, frames in nuisance.items():
        altered[unit] = {}
        for key, arms in frames.items():
            for arm, methods in arms.items():
                for method, row in methods.items():
                    base = records[unit][key][arm]
                    row["pass"] = predict(row, gates)
                    row["rough_change"] = row["rough"] - base["rough"]
                    row["ocr_change"] = row["ocr"] - base["ocr"]
                    row["rough_flip"] = row["pass"]["rough"] != base["pass"]["rough"]
                    altered[unit].setdefault(arm, {}).setdefault(method, []).append(row)
    nuisance_summary = {unit: {arm: {m: dict(n=len(rows), passes=rates(rows),
                         rough_flips=sum(r["rough_flip"] for r in rows),
                         median_rough_delta=float(np.median([r["rough_change"] for r in rows])),
                         median_ocr_delta=float(np.median([r["ocr_change"] for r in rows])))
                         for m, rows in methods.items()} for arm, methods in arms.items()}
                        for unit, arms in altered.items()}
    atomic_json(OUT / "roughness_gate.json", dict(gates=gates, arms=report_summary(records),
                labelled=label_metrics(records), nuisance=nuisance_summary, frames=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args)
