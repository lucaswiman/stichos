"""Paired target spatial intervals for donor-ranked attention probes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ink_head_probe import ARMS, CORE, SEEDS, SHIFTS
from report_surface import OBJECTS, OUT, block_summary, bootstrap_ap
from train_cubes import write_json


def within_crop_ap(pred, labels, rows, obj):
    """Average enrichment over each crop's own ink prevalence, ignoring between-crop scores."""
    out = []
    for prediction, label, row in zip(pred, labels, rows):
        if row["object"] != obj:
            continue
        known = label != 0
        target = label[known] == 2
        if target.any() and not target.all():
            ap = [average_precision_score(
                target, prediction[32 + dy:96 + dy, 32 + dx:96 + dx][known]) for dy, dx in SHIFTS]
            out.append(np.asarray(ap) - target.mean())
    values = np.stack(out).mean(0)
    return dict(crops=len(out), aligned_enrichment=float(values[0]),
                shifted_enrichment=float(values[1:].mean()),
                delta=float(values[0] - values[1:].mean()))


def summarize(root):
    folder = root / "ink_heads"
    ranks = json.loads((folder / "ranked_ids.json").read_text())["seeds"]
    data = json.loads((folder / "probe_results.json").read_text())["results"]
    rows = json.loads((root / "manifest.json").read_text())["eval"]
    labels = np.load(root / "eval_label.npy", mmap_mode="r")[:, CORE, CORE]
    summary = {}
    for obj in OBJECTS:
        observations = []
        for seed in SEEDS:
            by_arm = {}
            for arm in ARMS:
                top = ranks[seed][arm][0]
                layer, head = int(top["layer"]), int(top["head"])
                names = (f"L{layer}H{head}", f"L{layer}_all", "all_layers", "raw_ct")
                target = data[str(seed)][arm]["targets"]
                boot = {}
                local = None
                with np.load(folder / f"{arm}_{seed}_selected_scores.npz", allow_pickle=False) as archive:
                    for name in names:
                        prediction = archive[name]
                        views = SHIFTS if name == names[0] else ((0, 0),)
                        if name == names[0]:
                            local = within_crop_ap(prediction, labels, rows, obj)
                        estimates = []
                        for dy, dx in views:
                            plane = prediction[:, 32 + dy:96 + dy, 32 + dx:96 + dx]
                            hist = block_summary(plane, labels, rows, obj)
                            blocks = len(hist)
                            weights = np.random.default_rng(26419).multinomial(
                                blocks, np.full(blocks, 1 / blocks), size=1000)
                            estimates.append(bootstrap_ap(hist, weights))
                        boot[name] = np.stack(estimates)
                by_arm[arm] = dict(id=names[0], metrics={name: target[name][obj] for name in names},
                                   names=names, boot=boot, local=local)
            observations.append(by_arm)
        metrics = {arm: {
            "rank1_ap": [r[arm]["metrics"][r[arm]["names"][0]]["ap"] for r in observations],
            "rank1_shifted_ap": [r[arm]["metrics"][r[arm]["names"][0]]["shifted_ap"] for r in observations],
            "same_layer_ap": [r[arm]["metrics"][r[arm]["names"][1]]["ap"] for r in observations],
            "all_layers_ap": [r[arm]["metrics"]["all_layers"]["ap"] for r in observations],
            "raw_ct_ap": [r[arm]["metrics"]["raw_ct"]["ap"] for r in observations],
            "within_crop_ap": [r[arm]["local"] for r in observations],
        } for arm in ARMS}
        both = np.stack([r["both"]["boot"][r["both"]["names"][0]] for r in observations])
        random = np.stack([r["random"]["boot"][r["random"]["names"][0]] for r in observations])
        layer = np.stack([r["both"]["boot"][r["both"]["names"][1]][0] for r in observations])
        raw = np.stack([r["both"]["boot"]["raw_ct"][0] for r in observations])
        differences = {
            "pretrained_minus_random_rank1": (both[:, 0] - random[:, 0]).mean(0),
            "pretrained_minus_own_shift": (both[:, 0] - both[:, 1:].mean(1)).mean(0),
            "pretrained_minus_own_layer_all_heads": (both[:, 0] - layer).mean(0),
            "pretrained_minus_raw_ct": (both[:, 0] - raw).mean(0),
        }
        intervals = {name: np.nanquantile(value, [.0125, .9875]).tolist()
                     for name, value in differences.items()}
        summary[obj] = dict(metrics=metrics, intervals_97p5=intervals, spatial_blocks=blocks)
    write_json(folder / "target_intervals.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=OUT)
    summarize(parser.parse_args().data_root)
