"""Measure fine spatial ink alignment while preserving the token readout phase."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_surface import OBJECTS, OUT, ROOT, block_summary, bootstrap_ap


SHIFTS = ((0, 0), (-16, 0), (16, 0), (0, -16), (0, 16))


def reference(rows):
    scores = np.zeros((len(rows), 64, 64), dtype=np.float32)
    for segment in {r["segment"] for r in rows}:
        maps = ROOT / "data" / segment / "maps"
        original = np.load(maps / "argus256.npy", mmap_mode="r")
        oy, ox = json.loads((maps / "crop.json").read_text())["origin"]
        for i, row in enumerate(rows):
            if row["segment"] == segment:
                y, x = row["y"] + 32 - oy, row["x"] + 32 - ox
                scores[i] = original[y:y+64, x:x+64]
    return scores


def main(include_scale, include_schedule):
    rows = json.loads((OUT / "manifest.json").read_text())["eval"]
    labels = np.load(OUT / "eval_label.npy", mmap_mode="r")[:, 48:80, 48:80]
    run = OUT / "transformer_run"
    models = {"Argus": [reference(rows)]}
    for budget in ("low", "full"):
        for arm in ("scratch", "outpaint"):
            models[f"{arm} {budget}"] = [np.load(run / f"{arm}_{seed}_{budget}_tune_scores.npy", mmap_mode="r")
                                          for seed in range(3)]
    if include_scale:
        for family in ("expanded", "long", "expanded_long"):
            for budget in ("low", "full"):
                folder = OUT / f"transformer_scale_{family}"
                models[f"{family.replace('_', ' ')} outpaint {budget}"] = [
                    np.load(folder / f"outpaint_{seed}_{budget}_tune_scores.npy", mmap_mode="r")
                    for seed in range(3)]
    if include_schedule:
        schedule = OUT / "transformer_full_schedule"
        for arm in ("scratch", "outpaint"):
            models[f"{arm} at 3,856 full-label updates"] = [
                np.load(schedule / f"{arm}_{seed}_plus3456_scores.npy", mmap_mode="r") for seed in range(3)]
    output = {}
    for name, predictions in models.items():
        output[name] = {}
        for obj in OBJECTS:
            ix = np.asarray([i for i, row in enumerate(rows) if row["object"] == obj])
            mask = labels[ix] != 0
            truth = labels[ix][mask] == 2
            per_seed, samples = [], []
            for scores in predictions:
                repeated, ap = [], []
                for y, x in SHIFTS:
                    local = scores[:, 16+y:48+y, 16+x:48+x]
                    ap.append(average_precision_score(truth, local[ix][mask]))
                    counts = block_summary(local, labels, rows, obj)
                    weights = np.random.default_rng(1804).multinomial(
                        len(counts), np.full(len(counts), 1 / len(counts)), size=500)
                    repeated.append(bootstrap_ap(counts, weights))
                per_seed.append(ap)
                samples.append(repeated[0] - np.mean(repeated[1:], axis=0))
            aligned = float(np.mean(np.array(per_seed)[:, 0]))
            shifted = float(np.mean(np.array(per_seed)[:, 1:]))
            output[name][obj] = dict(seed_ap=per_seed, aligned=aligned, shifted=shifted, difference=aligned-shifted,
                ci95=np.nanquantile(np.mean(samples, axis=0), [.025,.975]).tolist(),
                n=int(mask.sum()), prevalence=float(truth.mean()))
    (OUT / "transformer_alignment.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    lines = ["# Does the score localize ink inside each crop?", "",
             "Every model was evaluated on the same central 32 × 32 labelled area inside each held-out 64 × 64 score map. "
             "We displaced the predictions by 16 pixels in each of four cardinal directions and averaged the four AP values. "
             "This preserves position within each 8 × 8 output tile. All displaced pixels come from the same real crop, "
             "without padding or wraparound. Neighbouring positions may contain the same stroke. Intervals use 500 "
             "paired spatial block resamples, averaging over the three fixed training seeds where applicable. "
             "Argus supplies a positive control with different training exposure.", "",
             "| Model | Target | Aligned AP | Shifted AP | Difference [95% interval] |",
             "|---|---|---:|---:|---:|"]
    for arm, objects in output.items():
        for obj, r in objects.items():
            lines.append(f"| {arm} | {obj} | {r['aligned']:.3f} | {r['shifted']:.3f} | "
                         f"{r['difference']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] |")
    lines.extend(["","[Exact per-seed and per-shift data](transformer_alignment.json)"])
    (OUT / "transformer_alignment.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-scale", action="store_true")
    parser.add_argument("--include-schedule", action="store_true")
    args = parser.parse_args()
    main(args.include_scale, args.include_schedule)
