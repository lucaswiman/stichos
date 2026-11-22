"""Check PHerc. 1451 map coverage and compare registered stroke-scale responses.

See outputs/depthscan/frozen1451/agreement_protocol.md. This analysis uses
only CPU and also runs with `--surface control` for PHerc0841.
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
from ds_ocr_search import SIZES, grid
from frozen1451 import RESULTS, ROOT, SURFACES


BLOCK = 4
SHIFT = 128 // BLOCK
OFFSETS = ((0, 0), (0, -SHIFT), (0, SHIFT), (-SHIFT, 0), (SHIFT, 0))
MODELS = ("argus", "tequila", "ink9um")
PAIRS = tuple(combinations(MODELS, 2))


def load_map(row, valid):
    raw = np.load(ROOT / row["path"], mmap_mode="r")
    image = raw if row["index"] is None else raw[row["index"]]
    if image.shape != valid.shape or image.dtype != np.uint8 or np.any(image[~valid]):
        raise ValueError(f"Invalid map shape, encoding or mask in {row['path']}")
    pixels = image[valid]
    return image, dict(
        mean=float(pixels.mean() / 255), share_above_half=float(np.mean(pixels >= 128)),
        nonzero_share=float(np.mean(pixels > 0)),
    )


def blocks(image):
    h, w = image.shape
    h, w = h // BLOCK, w // BLOCK
    return cv2.resize(image[:h * BLOCK, :w * BLOCK].astype(np.float32), (w, h),
                      interpolation=cv2.INTER_AREA)


def gaussian(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma / BLOCK)


class Bandpass:
    def __init__(self, valid):
        self.valid = valid
        coverage = blocks(valid)
        self.whole = coverage == 1
        self.denominators = [np.maximum(gaussian(coverage, sigma), 1e-6) for sigma in (4, 40)]

    def transform(self, image):
        small = blocks(image * self.valid)
        low, high = (gaussian(small, sigma) / denom
                     for sigma, denom in zip((4, 40), self.denominators))
        return low - high


def matched_frames(mask):
    whole = blocks(mask) == 1
    h, w = whole.shape
    shift = SHIFT
    interior = (slice(shift, h - shift), slice(shift, w - shift))
    def displaced(dy, dx):
        return slice(shift + dy, h - shift + dy), slice(shift + dx, w - shift + dx)
    views = [displaced(y, x) for y, x in OFFSETS]
    support = np.logical_and.reduce([whole[view] for view in views])
    return interior, views, support


def correlation(a, b):
    a = a - a.mean(dtype=np.float64)
    b = b - b.mean(dtype=np.float64)
    denom = np.sqrt(np.sum(a * a, dtype=np.float64) * np.sum(b * b, dtype=np.float64))
    return float(np.sum(a * b, dtype=np.float64) / denom) if denom > 0 else None


def measure(a, b, opposite, valid, frame_grids):
    """With full-map bandpasses, compare the same interior support for every shift."""
    output = []
    for size, positions in frame_grids.items():
        n = size // BLOCK
        for y, x in positions:
            iy, ix = y // BLOCK, x // BLOCK
            sl = np.s_[iy:iy + n, ix:ix + n]
            full = np.s_[y:y + size, x:x + size]
            interior, views, support = matched_frames(valid[full])
            if not support.any():
                continue
            lhs = a[sl][interior][support]
            at_offsets = [correlation(lhs, b[sl][view][support]) for view in views]
            opposite_r = correlation(lhs, opposite[sl][interior][support]) if opposite is not None else None
            aligned, *shifted = at_offsets
            if aligned is None or any(r is None for r in shifted):
                continue
            output.append(dict(
                size=size, yx=[y, x], n_blocks=int(support.sum()), aligned=aligned,
                shifts=shifted, shifted=float(np.mean(shifted)), opposite=opposite_r,
            ))
    return output


def reduce(rows, size):
    selected = [row for row in rows if row["size"] == size]
    if not selected:
        return dict(size=size, n=0, aligned=None, shifted=None, opposite=None)
    return dict(size=size, n=len(selected), **{
        k: float(np.mean(values)) if (values := [r[k] for r in selected if r[k] is not None]) else None
        for k in ("aligned", "shifted", "opposite")
    })


def check_surface(surface):
    valid = np.load(ROOT / surface["valid_path"])
    frame_grids = {size: grid(valid, size) for size in SIZES}
    band = Bandpass(valid)
    responses = []
    agreements = []
    depths = sorted({row["k_centre"] for row in surface["maps"]})
    for depth in depths:
        bands = {}
        for row in surface["maps"]:
            if row["k_centre"] != depth:
                continue
            key = {k: row[k] for k in ("model", "k_centre", "order")}
            image, stats = load_map(row, valid)
            bands[row["model"], row["order"]] = band.transform(image)
            responses.append(dict(**key, **stats))
        for order, other in (("up", "down"), ("down", "up")):
            for first, second in PAIRS:
                rows = measure(bands[first, order], bands[second, order], bands[second, other],
                               valid, frame_grids)
                agreements.append(dict(k_centre=depth, order=order, first=first, second=second,
                                       frames=rows, means=[reduce(rows, size) for size in SIZES]))
    return dict(responses=responses, agreements=agreements)


def positive_control():
    base = ROOT / "data/pherc0841_w00"
    crop = json.loads((base / "maps/crop.json").read_text())
    y, x = crop["origin"]
    h, w = crop["shape"]
    native_valid = np.load(base / "valid96.npy")
    fine = {order: np.load(base / f"maps/argus256_fine_{order}.npy", mmap_mode="r")
            for order in ("up", "down")}
    valid = native_valid & (fine["up"] > 0) & (fine["down"] > 0)
    # Place the native-scan crop on the uncropped fine Argus grid.
    bounds = np.s_[y:min(y + h, valid.shape[0]), x:min(x + w, valid.shape[1])]
    exists = np.zeros_like(valid)
    exists[bounds] = True
    valid &= exists
    frame_grids = {size: grid(valid, size) for size in SIZES}
    band = Bandpass(valid)
    bands = {f"fine_argus_{order}": band.transform(image) for order, image in fine.items()}
    bh, bw = valid[bounds].shape
    for model in ("tequila", "ink9um"):
        full = np.zeros(valid.shape, np.float32)
        native = np.load(base / f"maps/{model}.npy", mmap_mode="r")
        assert native.shape == (h, w)
        full[bounds] = native[:bh, :bw]
        bands[f"native_{model}"] = band.transform(full)
    pairs = [(f"fine_argus_{order}", f"native_{model}")
             for order in ("up", "down") for model in ("tequila", "ink9um")]
    pairs.append(("native_tequila", "native_ink9um"))
    result = []
    for first, second in pairs:
        rows = measure(bands[first], bands[second], None, valid, frame_grids)
        result.append(dict(first=first, second=second, frames=rows,
                           means=[reduce(rows, size) for size in SIZES]))
    return result


def write_outputs(unit, result):
    file = RESULTS / f"agreement_{unit}.json"
    file.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(file, flush=True)


def summarize():
    lines = [
        "# PHerc. 1451 frozen detector map checks", "",
        "All 54 maps matched their expected encoding, shape, and valid domain. "
        "The comparison used 128-pixel Tequila and Ink9um tiles and cached 256-pixel Argus tiles.", "",
        "| Surface | Detector | Mean map probability range | Pixel share above 0.5 |",
        "|---|---|---:|---:|",
    ]
    reports = {unit: json.loads((RESULTS / f"agreement_{unit}.json").read_text()) for unit in SURFACES}
    def limits(values):
        return f"{min(values):.3f}–{max(values):.3f}"
    for unit, report in reports.items():
        for model in MODELS:
            rows = [r for r in report["responses"] if r["model"] == model]
            mean = limits([row["mean"] for row in rows])
            share = limits([row["share_above_half"] for row in rows])
            lines.append(f"| {unit} | {model} | {mean} | {share} |")
    lines += [
        "", "## Stroke-scale correlation in 1024-pixel frames", "",
        "Ranges span the three depths and both orders for each surface. Each entry is a range of equal-frame means. "
        "The JSON includes each frame and the 1536-pixel comparison.", "",
        "| Surface | Detector pair | Registered | Shifted 128 px | Second detector reversed |",
        "|---|---|---:|---:|---:|",
    ]
    for unit, report in reports.items():
        for first, second in PAIRS:
            means = [row["means"][0] for row in report["agreements"] if (row["first"], row["second"]) == (first, second)]
            stats = " | ".join(limits([r[k] for r in means]) for k in ("aligned", "shifted", "opposite"))
            lines.append(f"| {unit} | {first} / {second} | {stats} |")
    lines += [
        "", "## PHerc0841 registered positive control", "",
        "| Detector pair | 1024-pixel frames | Registered | Shifted 128 px |",
        "|---|---:|---:|---:|",
    ]
    for row in json.loads((RESULTS / "agreement_control.json").read_text()):
        m = row["means"][0]
        lines.append(f"| {row['first']} / {row['second']} | {m['n']} | {m['aligned']:.3f} | {m['shifted']:.3f} |")
    lines += [
        "", "The PHerc. 1451 maps use one acquisition. Registration of strokes or scan texture may raise the "
        "correlations. The PHerc0841 cross-acquisition comparison used the fine Argus map and two native-scan maps.",
    ]
    (RESULTS / "agreement.md").write_text("\n".join(lines) + "\n")


def candidate_contact(plan, endpoint):
    """Render the strongest frame at the selected OCR search setting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads((RESULTS.parent / "ocr_search/1451_summary.json").read_text())
    winner = summary["all"][endpoint]["setting"]
    unit, depth, size = (winner[k] for k in ("unit", "k", "size"))
    y, x = winner["yx"]
    surface = plan["surfaces"][unit]
    valid = np.load(ROOT / surface["valid_path"])
    bounds = np.s_[y:y + size, x:x + size]
    extent = (0, size * 0.0096, size * 0.0096, 0)
    titles = {"argus": "Argus-v3", "tequila": "Tequila", "ink9um": "Ink9um"}
    cmap = plt.get_cmap("gray").with_extremes(bad="#96b6c7")
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.6), sharex=True, sharey=True,
                             layout="constrained")
    for iy, order in enumerate(("up", "down")):
        for ix, model in enumerate(MODELS):
            row = next(r for r in surface["maps"] if (r["model"], r["order"], r["k_centre"]) == (model, order, depth))
            base, _ = load_map(row, valid)
            field = np.ma.array(base[bounds] / 255, mask=~valid[bounds])
            ax = axes[iy, ix]
            artist = ax.imshow(field, vmin=0, vmax=1, cmap=cmap, extent=extent, interpolation="antialiased")
            ax.set_xticks([])
            ax.set_yticks([])
            if iy == 0:
                ax.set_title(titles[model])
            if ix == 0:
                ax.set_ylabel(f"{order.capitalize()} depth order")
    axes[1, 0].plot([0.5, 2.5], [extent[2] - 0.5] * 2, color="white", lw=2)
    axes[1, 0].text(1.5, extent[2] - 0.8, "2 mm", color="white", fontsize=8, ha="center")
    fig.colorbar(artist, ax=axes, shrink=0.65, label="Model probability")
    fig.suptitle(f"PHerc. 1451 {unit} at {depth * 9.6:+.0f} µm\n"
                 f"{size} px field at row {y}, column {x} on the 9.6 µm grid")
    fig.supxlabel("Blue marks gaps in the released surface.", fontsize=10)
    out = RESULTS / "candidate.png"
    tmp = out.with_suffix(".partial.png")
    fig.savefig(tmp, dpi=180)
    plt.close(fig)
    tmp.replace(out)
    print(out, flush=True)
    agreement = json.loads((RESULTS / f"agreement_{unit}.json").read_text())["agreements"]
    pairs = []
    for row in agreement:
        if row["k_centre"] != depth:
            continue
        frame = next((r for r in row["frames"] if r["size"] == size and r["yx"] == [y, x]), None)
        means = next(r for r in row["means"] if r["size"] == size)
        pairs.append(dict(order=row["order"], first=row["first"], second=row["second"],
                          frame=frame, means=means))
    write_outputs("candidate", dict(setting=winner, endpoint=endpoint, pairs=pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", choices=(*SURFACES, "control", "all"), default="all")
    parser.add_argument("--candidate-contact", choices=("mean", "peak"))
    args = parser.parse_args()
    plan = json.loads((RESULTS / "manifest.json").read_text())
    if args.candidate_contact:
        candidate_contact(plan, args.candidate_contact)
        return
    cv2.setNumThreads(2)
    if args.surface in ("control", "all"):
        write_outputs("control", positive_control())
    for unit, surface in plan["surfaces"].items():
        if args.surface in (unit, "all"):
            write_outputs(unit, check_surface(surface))
    if args.surface == "all":
        summarize()


if __name__ == "__main__":
    main()
