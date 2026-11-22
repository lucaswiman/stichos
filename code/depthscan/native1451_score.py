"""Score native Hecate and reduced readers on the preregistered common pixels."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native1451 import CENTER_PLANES, CONTROL, DATA, FRAME, OUT, PAD, PITCH, RATIO, ROOT, UNITS, WORK, control_labels

sys.path.insert(0, str(ROOT / "code" / "unread"))
import a1447_lib as letters

FROZEN = OUT / "frozen1451" / "manifest.json"
CALIBRATED = OUT / "ocr_search" / "native_summary.json"
MODELS = ("Hecate 2.4", "argus", "tequila", "ink9um")
ORDERS = ("up", "down")


def read_comparisons(unit, crop):
    if unit == CONTROL:
        paths = DATA / "pherc0841_w00" / "maps"
        return {(0, order, "argus"): np.load(paths / f"argus256_fine_{order}.npy",
                                             mmap_mode="r")[crop].astype(np.float32)
                for order in ORDERS}
    refs = json.loads(FROZEN.read_text())["surfaces"][unit]
    result = {}
    for row in refs["maps"]:
        filename = ROOT / row["path"]
        if not filename.exists():
            continue
        values = np.load(filename, mmap_mode="r")
        if row["index"] is not None:
            values = values[row["index"]]
        key = (round(row["depth_um"] / PITCH), row["order"], row["model"])
        result[key] = values[crop].astype(np.float32) / 255
    return result


def read_native(unit):
    base = WORK / unit
    maps = {}
    for center in CENTER_PLANES[unit]:
        for order in ORDERS:
            path = base / f"hecate_{center:+d}_{order}.npy"
            if path.exists():
                maps[(center, order, "Hecate 2.4")] = np.load(path)
    return maps


def autocentered(values):
    return values - cv2.GaussianBlur(values, (0, 0), sigmaX=40)


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else None


def read_valid(unit, crop):
    base = WORK / unit
    source = base / "full_valid96.npy"
    valid = np.load(source if source.exists() else base / "center_valid96.npy")
    root = DATA / ("pherc0841_w00" if unit == CONTROL else "pherc1451_scan")
    file = "valid96.npy" if unit == CONTROL else f"{unit}_valid.npy"
    return valid & np.load(root / file, mmap_mode="r")[crop]


def near_surface_ct_peak(unit):
    source = np.load(WORK / unit / "full_ct.npy", mmap_mode="r")
    pad = PAD * RATIO
    # Evaluate the unguarded physical footprint at a fixed 38.4 µm stride.
    profiles = source[:, pad:-pad:16, pad:-pad:16].mean(axis=(1, 2))
    first = min(CENTER_PLANES[unit]) - 32
    depth = (np.arange(first, first + len(profiles)) + 0.5) * PITCH
    band = np.abs(depth) <= 45
    return round(float(depth[band][profiles[band].argmax()]), 1)


def score(unit, spec, models):
    y, x = spec["y"], spec["x"]
    crop = np.s_[y:y + FRAME, x:x + FRAME]
    native = read_native(unit)
    if not native:
        return None
    maps = native | read_comparisons(unit, crop)
    valid = read_valid(unit, crop)
    if unit == CONTROL:
        ink, mask = control_labels()
        mask = mask[crop] & valid
        ink = ink[crop][mask]
    inner = valid.copy()
    inner[:64] = inner[-64:] = inner[:, :64] = inner[:, -64:] = False
    rows = []
    hipass = {key: autocentered(np.where(valid, values, 0).astype(np.float32))[inner]
              for key, values in maps.items()}
    for (center, order, model), values in maps.items():
        if not any((center, direction, "Hecate 2.4") in native for direction in ORDERS):
            continue
        ref = torch.from_numpy(np.where(valid, values, 0).astype(np.float32)).cuda()
        ref_scores = [(letters.lscore(net, ref), letters.lscore(net, ref.flip(1))) for net in models]
        row = dict(center_um=round(center * PITCH, 1), order=order, model=model,
                   ink_share=float((values[valid] > 0.5).mean()),
                   probability_mean=float(values[valid].mean()),
                   fold_a=np.mean(ref_scores[0]).item(), fold_b=np.mean(ref_scores[1]).item(),
                   fold_a_original=ref_scores[0][0], fold_b_original=ref_scores[1][0])
        if model == "Hecate 2.4":
            other_order = "down" if order == "up" else "up"
            anchor = hipass[(center, order, model)]
            for candidate in MODELS:
                match = (center, order, candidate)
                reverse = (center, other_order, candidate)
                if match in hipass and candidate != model:
                    row[f"r_{candidate}_same"] = correlation(anchor, hipass[match])
                if reverse in hipass:
                    row[f"r_{candidate}_reverse"] = correlation(anchor, hipass[reverse])
        if unit == CONTROL:
            prediction = values[mask]
            row.update(auc=roc_auc_score(ink, prediction), ap=average_precision_score(ink, prediction))
        rows.append(row)
    rows.sort(key=lambda v: (CENTER_PLANES[unit].index(round(v["center_um"] / PITCH)),
                             ORDERS.index(v["order"]), MODELS.index(v["model"])))
    report = dict(position_yx=[y, x], valid_pixels=int(valid.sum()), rows=rows,
                  mean_ct_peak_um_within_45um=near_surface_ct_peak(unit),
                  complete_conditions=sum((center, order, "Hecate 2.4") in native
                                          for center in CENTER_PLANES[unit] for order in ORDERS))
    if unit == CONTROL:
        report.update(label_pixels=int(mask.sum()), ink_label_pixels=int(ink.sum()))
        auc = {(v["center_um"], v["order"]): v["auc"] for v in rows if v["model"] == "Hecate 2.4"}
        pairs = [(auc[(u, "up")], auc[(u, "down")]) for u, d in auc if d == "up" and (u, "down") in auc]
        report["control_gate"] = any(max(a, b) >= 0.75 and abs(a - b) >= 0.10 for a, b in pairs)
    return report, maps


def compose_gallery(results, prediction_maps):
    columns = [(model, order) for model in MODELS for order in ORDERS]
    units = [u for u in UNITS if u in results]
    if not units:
        return
    fig, axes = plt.subplots(len(units), len(columns), figsize=(18, 2.65 * len(units)), squeeze=False)
    for i, unit in enumerate(units):
        center = CENTER_PLANES[unit][0]
        for j, (model, order) in enumerate(columns):
            ax = axes[i, j]
            ax.axis("off")
            values = prediction_maps[unit].get((center, order, model))
            if j == 0:
                ax.text(0, 1.19, f"{unit}, {center * PITCH:+.1f} µm", transform=ax.transAxes,
                        color="black", fontsize=9)
            if values is not None:
                ax.imshow(values, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{model} {order}", fontsize=8, y=0.99)
    fig.subplots_adjust(wspace=0.025, hspace=0.33)
    fig.savefig(OUT / "native1451_gallery.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def compose_control_gallery(spec, maps):
    y, x = spec["y"], spec["x"]
    crop = np.s_[y:y + FRAME, x:x + FRAME]
    ink, mask = control_labels()
    labels = ink[crop] & mask[crop] & read_valid(CONTROL, crop)
    images = [("Team validation labels", labels)]
    for model in MODELS[:2]:
        for order in ORDERS:
            values = maps.get((0, order, model))
            if values is not None:
                images.append((f"{model} {order}", values))
    fig, axes = plt.subplots(1, len(images), figsize=(13.5, 3), squeeze=False)
    for ax, (name, values) in zip(axes[0], images, strict=True):
        ax.axis("off")
        ax.imshow(values, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name, fontsize=10)
    fig.subplots_adjust(wspace=0.03)
    fig.savefig(OUT / "native1451_control.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def compose_depth_gallery(results, prediction_maps):
    units = [u for u in (CONTROL, *UNITS) if u in results]
    fig, axes = plt.subplots(len(units), 6, figsize=(15, 2.72 * len(units)), squeeze=False)
    for i, unit in enumerate(units):
        pairs = [(k, order) for k in sorted(CENTER_PLANES[unit]) for order in ORDERS]
        for j, (center, order) in enumerate(pairs):
            ax = axes[i, j]
            ax.axis("off")
            values = prediction_maps[unit].get((center, order, "Hecate 2.4"))
            if j == 0:
                ax.text(0, 1.19, unit, transform=ax.transAxes, fontsize=10, color="black")
            if values is not None:
                ax.imshow(values, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{center * PITCH:+.1f} µm {order}", fontsize=9, y=0.99)
    fig.subplots_adjust(wspace=0.025, hspace=0.27)
    fig.savefig(OUT / "native1451_depth_gallery.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def compose_calibrated_peak(summary, prediction_maps):
    peak = summary["hecate"]["peak"]
    setting = peak["setting"]
    unit, center, order = setting["unit"], setting["k"], setting["order"]
    reverse = "down" if order == "up" else "up"
    views = [("Hecate 2.4", order), ("Hecate 2.4", reverse)]
    views.extend((model, order) for model in MODELS[1:])
    fig, axes = plt.subplots(1, len(views), figsize=(13.8, 3), squeeze=False)
    for ax, (model, direction) in zip(axes[0], views, strict=True):
        ax.axis("off")
        ax.imshow(prediction_maps[unit][(center, direction, model)],
                  cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{model} {direction}", fontsize=10)
    fig.suptitle(f"PHerc. 1451 {unit} · {setting['center_um']:+.1f} µm · "
                 f"highest native LetterSeg score {peak['score']:+.3f} · "
                 f"search-calibrated rank {peak['rank']}/{peak['layouts']}", fontsize=12)
    fig.subplots_adjust(wspace=0.03, top=0.8)
    fig.savefig(OUT / "native1451_calibrated_peak.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def fmt(value, signed=False):
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def write_report(results, calibrated=None):
    path = OUT / "native1451_results.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    lines = ["# PHerc. 1451 native Hecate pilot", "",
             "Each target row uses one preselected 0.966 cm² crop on the same 9.6 µm lattice. "
             "Native Hecate predictions were pooled 4×4 from the 2.4 µm grid. Each LetterSeg score averages "
             "original and left–right reflected views. The original-view score is also in the JSON.",
             "",
             "High-pass correlations use a Gaussian subtraction of σ=40 pixels and the common valid interior. "
             "Each reduced-reader comparator cell gives matching and opposite depth-order correlations at the same center.",
             ""]
    if calibrated:
        peak = calibrated["hecate"]["peak"]
        setting = peak["setting"]
        lines += [f"The mirror-invariant layout search peaked on {setting['unit']} at "
                  f"{setting['center_um']:+.1f} µm, order {setting['order']}. "
                  f"Its score was {peak['score']:+.3f} versus "
                  f"{calibrated['opposite_order_mean_at_winner']:+.3f} in the paired order. "
                  f"It ranked {peak['rank']}/{peak['layouts']} against the maxima from size-matched shuffled searches.",
                  "",
                  "[Registered images for the highest-scoring setting](native1451_calibrated_peak.png) · "
                  "[Complete layout calibration](ocr_search/native_summary.json)", ""]
    for unit, values in results.items():
        control = unit == CONTROL
        lines += [f"## {unit}", "",
                  f"Coarse origin (y, x) {tuple(values['position_yx'])}. "
                  f"Common valid area {values['valid_pixels'] * (9.6e-4)**2:.3f} cm². "
                  f"The mean CT intensity within ±45 µm peaks at {values['mean_ct_peak_um_within_45um']:+.1f} µm. "
                  f"Hecate order/depth combinations completed {values['complete_conditions']}/6.", ""]
        if control:
            lines += [f"Positive-control gate {'passes' if values['control_gate'] else 'pending or fails'}. "
                      f"Evaluated {values['label_pixels']:,} validation pixels, including {values['ink_label_pixels']:,} "
                      "ink pixels. Hecate's training overlap with this reference is unknown.", "",
                      "The cached Argus reference is the same crop. Its nominal 0 µm condition uses "
                      "planes −8 through +7, with a physical midpoint of −4.8 µm.", ""]
        last = ("AUC", "AP") if control else ("r vs Hecate reverse", "r vs Argus", "r vs Tequila", "r vs Ink9um")
        depth_col = "Nominal center (µm)" if control else "Center (µm)"
        columns = (depth_col, "Order", "Model", "Ink share", "LetterSeg A / B", *last)
        lines += ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        for row in values["rows"]:
            a, b = fmt(row["fold_a"], signed=True), fmt(row["fold_b"], signed=True)
            start = [f"{row['center_um']:+.1f}", row["order"], row["model"], fmt(row["ink_share"]), f"{a} / {b}"]
            if control:
                end = [fmt(row[k]) for k in ("auc", "ap")]
            else:
                own_reverse = row.get("r_Hecate 2.4_reverse")
                end = ["—" if own_reverse is None else fmt(own_reverse, signed=True)]
                for model in MODELS[1:]:
                    pair = [row.get(f"r_{model}_{suffix}") for suffix in ("same", "reverse")]
                    end.append(" / ".join("—" if a is None else fmt(a, signed=True) for a in pair))
            lines.append("| " + " | ".join(start + end) + " |")
        lines.append("")
    (OUT / "native1451_results.md").write_text("\n".join(lines) + "\n")


def main():
    model_folds = [letters.LSM.load(fold) for fold in ("foldA", "foldB")]
    plan = json.loads((OUT / "native1451_protocol.json").read_text())
    results, maps = {}, {}
    for unit in (CONTROL, *UNITS):
        outcome = score(unit, plan[unit], model_folds)
        if outcome:
            results[unit], maps[unit] = outcome
    if not results:
        raise RuntimeError("No completed native Hecate conditions found")
    calibrated = json.loads(CALIBRATED.read_text()) if CALIBRATED.exists() else None
    write_report(results, calibrated)
    compose_gallery(results, maps)
    compose_depth_gallery(results, maps)
    if CONTROL in results:
        compose_control_gallery(plan[CONTROL], maps[CONTROL])
    if calibrated:
        compose_calibrated_peak(calibrated, maps)


if __name__ == "__main__":
    main()
