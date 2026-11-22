"""Frozen PHerc0841 paired-acquisition test.

Run with .venv/bin/python -I code/depthscan/pair_stroke.py PHASE.
Run phases trace, select, calibrate, reveal in that order.
Protocol: outputs/depthscan/pair_stroke_protocol.md.
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/pherc0841_w00"
OUTPUT = ROOT / "outputs/depthscan"
PREFIX = OUTPUT / "pair_stroke"
TILE, SIDE, GUARD = 1024, 8, 128
SHIFTS = ((0, -128), (0, 128), (-128, 0), (128, 0))
SIGMAS = (4, 8, 16, 32)
ORDER = ("up", "down")
METHODS = ("letterseg", "raw_argus", *(f"gaussian_{s}" for s in SIGMAS), "wrong_order")
CHECKPOINT = ROOT / "outputs/letterseg/foldA.pt"


def path(suffix):
    return PREFIX.with_name(PREFIX.name + suffix)


def digest(filename):
    with filename.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(filename, result):
    filename.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def maps():
    raw = [np.load(DATA / f"maps/argus256_fine_{order}.npy", mmap_mode="r") for order in ORDER]
    native = np.load(DATA / "valid96.npy")
    origin = json.loads((DATA / "maps/crop.json").read_text())["origin"]
    height, width = json.loads((DATA / "maps/crop.json").read_text())["shape"]
    y, x = origin
    mapped = np.zeros(native.shape, bool)
    mapped[y:y + height, x:x + width] = True
    valid = mapped & native & (raw[0] > 0) & (raw[1] > 0)
    return raw, valid


def frames(valid):
    rows, cols = np.array(valid.shape) // TILE
    oy, ox = (np.array(valid.shape) - [rows * TILE, cols * TILE]) // 2
    for row, col in itertools.product(range(rows), range(cols)):
        y, x = int(oy + row * TILE), int(ox + col * TILE)
        share = float(valid[y:y + TILE, x:x + TILE].mean())
        if share >= 0.75:
            yield dict(row=row, col=col, y=y, x=x, valid_share=share,
                       split="calibration" if (row + 2 * col) % 4 == 0 else "holdout")


def tile(image, frame):
    y, x = frame["y"], frame["x"]
    return image[y:y + TILE, x:x + TILE]


def group_mean(image):
    return image.reshape(TILE // SIDE, SIDE, TILE // SIDE, SIDE).mean((1, 3), dtype=np.float32)


def trace(threads):
    import torch
    import torch.nn.functional as F

    for directory in ("letters_truth", "scoring_eval/hw"):
        sys.path.insert(0, str(ROOT / "code" / directory))
    import letterseg
    import pages

    torch.set_num_threads(threads)
    net = letterseg.LetterSeg(load=False)
    net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    net.eval()
    raw, valid = maps()
    layout = list(frames(valid))
    traces = []
    with torch.inference_mode():
        for frame in layout:
            mask = tile(valid, frame)
            inputs = np.stack([tile(image, frame).astype(np.float32) * mask for image in raw])
            images = F.adaptive_avg_pool2d(torch.from_numpy(inputs)[:, None], 192)
            ranked = pages.soft_rank(images)
            scores = net(torch.cat([ranked, ranked.flip(-1)]))[0].sigmoid()
            scores = (scores[:len(ORDER)] + scores[len(ORDER):].flip(-1)) / 2
            scaled = F.interpolate(scores, size=TILE, mode="bilinear", align_corners=False)
            traces.append([group_mean(image) for image in scaled[:, 0].numpy()])
            print(f"Traced row {frame['row']}, column {frame['col']} ({frame['split']})", flush=True)
    np.savez_compressed(path("_traces.npz"), scores=np.asarray(traces))
    sources = {
        str(f.relative_to(ROOT)): digest(f) for f in
        (CHECKPOINT, DATA / "maps/crop.json", DATA / "valid96.npy",
         *(DATA / f"maps/argus256_fine_{order}.npy" for order in ORDER))
    }
    write_json(path("_traces.json"), {"frames": layout, "sha256": sources})


def support(mask):
    whole = group_mean(mask) == 1
    eligible = whole.copy()
    for dy, dx in SHIFTS:
        eligible &= np.roll(whole, (-dy // SIDE, -dx // SIDE), axis=(0, 1))
    g = GUARD // SIDE
    eligible[:g, :] = False
    eligible[-g:, :] = False
    eligible[:, :g] = False
    eligible[:, -g:] = False
    return eligible


def select():
    raw, valid = maps()
    trace_info = json.loads(path("_traces.json").read_text())
    layout = list(frames(valid))
    assert layout == trace_info["frames"]
    traces = np.load(path("_traces.npz"))["scores"]
    selected = {method: [] for method in METHODS}
    diagnostics = []

    for i, frame in enumerate(layout):
        mask = tile(valid, frame)
        eligible = support(mask)
        raw_tiles = [tile(image, frame).astype(np.float32) * mask for image in raw]
        raw_cell = [group_mean(image) for image in raw_tiles]
        anchors = [values >= 0.5 for values in raw_cell]
        pools = []
        for values, anchor in zip(raw_cell, anchors):
            near_anchor = distance_transform_edt(~anchor) <= 64 / SIDE if anchor.any() else anchor
            pools.append(eligible & near_anchor & (values >= 0.05) & (values < 0.5))
        bins = [np.searchsorted(np.arange(5, 51) / 100, v, side="right") for v in raw_cell]

        score_maps = {"letterseg": traces[i, 0], "raw_argus": raw_cell[0],
                      "wrong_order": traces[i, 1]}
        for sigma in SIGMAS:
            filtered = cv2.GaussianBlur(raw_tiles[0], (0, 0), sigma)
            denominator = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
            score_maps[f"gaussian_{sigma}"] = group_mean(filtered / np.maximum(denominator, 1e-6))
        score_maps = {key: value.ravel() for key, value in score_maps.items()}

        frame_groups = {method: [] for method in METHODS}
        for conf_bin in range(1, 46):
            right, wrong = [
                np.flatnonzero((pool & (b == conf_bin)).ravel()) for pool, b in zip(pools, bins)
            ]
            trace_pool = right[score_maps["letterseg"][right] >= 0.5]
            quota = min(len(right) // 10, len(wrong) // 10, len(trace_pool))
            if quota == 0:
                continue
            for method in METHODS:
                pool = {"letterseg": trace_pool, "wrong_order": wrong}.get(method, right)
                index = np.argsort(-score_maps[method][pool], kind="stable")[:quota]
                frame_groups[method].append(pool[index])

        for method, groups in frame_groups.items():
            chosen = np.concatenate(groups) if groups else np.empty(0, dtype=int)
            assert len(chosen) == len(np.unique(chosen))
            gy, gx = np.unravel_index(chosen, eligible.shape)
            assert eligible[gy, gx].all()
            selected[method].extend(zip(np.full(len(chosen), i),
                                        frame["y"] + gy * SIDE, frame["x"] + gx * SIDE))
        chosen = len(frame_groups["letterseg"])
        wrong_chosen = (np.concatenate(frame_groups["wrong_order"]) if chosen
                        else np.empty(0, dtype=int))
        diagnostics.append(dict(
            footprints=int(eligible.sum()), raw_anchors=int((eligible & anchors[0]).sum()),
            eligible_right=int(pools[0].sum()), eligible_wrong=int(pools[1].sum()),
            trace_above_half_right=int((pools[0] & (traces[i, 0] >= 0.5)).sum()),
            trace_above_half_wrong=int((pools[1] & (traces[i, 1] >= 0.5)).sum()),
            selected=int(len(wrong_chosen)),
            selected_wrong_above_half=int((score_maps["wrong_order"][wrong_chosen] >= 0.5).sum()),
        ))
    selected = {m: np.asarray(coords, dtype=np.int32).reshape(-1, 3) for m, coords in selected.items()}
    assert all(len(coords) == len(selected["letterseg"]) for coords in selected.values())
    np.savez_compressed(path("_selections.npz"), **selected)
    manifest = {
        "protocol_sha256": digest(path("_protocol.md")),
        "script_sha256": digest(Path(__file__).resolve()),
        "trace_sha256": digest(path("_traces.npz")),
        "selection_sha256": digest(path("_selections.npz")),
        "frames": [f | d for f, d in zip(layout, diagnostics)],
    }
    write_json(path("_selections.json"), manifest)
    for split in ("calibration", "holdout"):
        available = [frame for frame in manifest["frames"] if frame["split"] == split]
        print(split, len(available), "non-overlapping frames,", sum(f["selected"] for f in available),
              "matched footprints", flush=True)


def native_scores():
    image = np.load(DATA / "maps/tequila.npy", mmap_mode="r")
    origin = json.loads((DATA / "maps/crop.json").read_text())["origin"]
    return image, origin


def pixels(coords, image, origin=(0, 0), shift=(0, 0)):
    span = np.arange(SIDE)
    y = coords[:, 1, None, None] + span[None, :, None] + shift[0] - origin[0]
    x = coords[:, 2, None, None] + span[None, None, :] + shift[1] - origin[1]
    assert np.all((y >= 0) & (y < image.shape[0])) and np.all((x >= 0) & (x < image.shape[1]))
    return image[y, x]


def read_selection():
    info = json.loads(path("_selections.json").read_text())
    actual = digest(path("_selections.npz"))
    if actual != info["selection_sha256"]:
        raise ValueError("Frozen footprint file does not match its selection manifest")
    return info, np.load(path("_selections.npz"))


def calibrate():
    info, selected = read_selection()
    frames = [i for i, f in enumerate(info["frames"]) if f["split"] == "calibration"]
    scores, origin = native_scores()
    right = selected["letterseg"][np.isin(selected["letterseg"][:, 0], frames)]
    wrong = selected["wrong_order"][np.isin(selected["wrong_order"][:, 0], frames)]
    wrong_null = pixels(wrong, scores, origin).mean((1, 2), dtype=np.float32)
    shift_null = np.concatenate([pixels(right, scores, origin, shift).mean((1, 2), dtype=np.float32)
                                 for shift in SHIFTS])
    if not len(wrong_null):
        raise ValueError("Calibration frames yielded no matched footprints")
    nulls = {key: dict(n=len(values), percentile_95=float(np.quantile(values, 0.95)))
             for key, values in (("wrong_order", wrong_null), ("lateral_shift", shift_null))}
    threshold = max(result["percentile_95"] for result in nulls.values())
    calibration = dict(threshold=threshold, nulls=nulls, frames=frames,
                       selection_sha256=info["selection_sha256"],
                       tequila_sha256=digest(DATA / "maps/tequila.npy"))
    write_json(path("_calibration.json"), calibration)
    print(f"Calibration Tequila threshold {threshold:.6f} from {len(right)} matched footprints", flush=True)


def paired(a, b):
    delta = np.asarray([x - y for x, y in zip(a, b) if x is not None and y is not None])
    n = len(delta)
    if not n:
        return dict(frames=0, difference=None, ci95=None, one_sided_p=None)
    if n == 1:
        return dict(frames=1, difference=float(delta[0]), ci95=None, one_sided_p=None)
    boot = np.random.default_rng(841).choice(delta, (20_000, n)).mean(1)
    signs = np.asarray(list(itertools.product((-1, 1), repeat=n)))
    p = ((signs @ delta) >= delta.sum() - 1e-12).mean()
    return dict(frames=n, difference=float(delta.mean()),
                ci95=np.quantile(boot, [0.025, 0.975]).tolist(), one_sided_p=float(p))


def metrics(coords, verifier, origin, labels, certainty, threshold, shift=(0, 0)):
    t = pixels(coords, verifier, origin, shift).mean((1, 2), dtype=np.float32)
    m = pixels(coords, certainty, shift=shift)
    label = pixels(coords, labels, shift=shift) > 0.5
    count, pos = int(m.sum()), int((label & m).sum())
    return dict(footprints=len(coords), verifier=float(t.mean()) if len(t) else None,
                confirmed=float((t >= threshold).mean()) if len(t) else None,
                labelled_pixels=count, ink_pixels=pos,
                label_precision=pos / count if count else None)


def reveal():
    info, selected = read_selection()
    calibration = json.loads(path("_calibration.json").read_text())
    if calibration["selection_sha256"] != info["selection_sha256"]:
        raise ValueError("Calibration does not refer to these frozen footprints")
    if calibration["tequila_sha256"] != digest(DATA / "maps/tequila.npy"):
        raise ValueError("Native verifier differs from the calibrated map")
    verifier, origin = native_scores()
    labels = np.load(DATA / "lab96.npy", mmap_mode="r")
    certainty = np.load(DATA / "mask96.npy", mmap_mode="r")
    threshold = calibration["threshold"]
    result = {"calibration": calibration, "frames": [], "holdout": {}}

    for i, frame in enumerate(info["frames"]):
        if frame["split"] != "holdout":
            continue
        coordinates = {key: selected[key][selected[key][:, 0] == i] for key in METHODS}
        outcomes = {key: metrics(coords, verifier, origin, labels, certainty, threshold)
                    for key, coords in coordinates.items()}
        reference = coordinates["letterseg"]
        shifted = [metrics(reference, verifier, origin, labels, certainty, threshold, shift)
                   for shift in SHIFTS]
        outcomes.update({f"shift_{y:+}_{x:+}": row for (y, x), row in zip(SHIFTS, shifted)})
        shift_mean = {}
        for key in shifted[0]:
            values = [d[key] for d in shifted]
            shift_mean[key] = float(np.mean(values)) if all(v is not None for v in values) else None
        outcomes["lateral_shift_mean"] = shift_mean
        overlap = {key: len(set(map(tuple, reference)) & set(map(tuple, coords)))
                   for key, coords in coordinates.items()}
        result["frames"].append(frame | dict(outcomes=outcomes, matched_footprint_overlap=overlap))
    fields = ("verifier", "confirmed", "label_precision")
    for method in result["frames"][0]["outcomes"]:
        rows = [f["outcomes"][method] for f in result["frames"]]
        summary = {field: float(np.mean([r[field] for r in rows if r[field] is not None]))
                   if any(r[field] is not None for r in rows) else None for field in fields}
        summary["labelled_pixels"] = sum(r["labelled_pixels"] for r in rows)
        summary["labelled_frames"] = sum(r["labelled_pixels"] > 0 for r in rows)
        summary["footprints"] = sum(r["footprints"] for r in rows)
        if method != "letterseg":
            reference = [f["outcomes"]["letterseg"] for f in result["frames"]]
            summary["letterseg_minus_control"] = {
                field: paired([r[field] for r in reference], [r[field] for r in rows])
                for field in fields
            }
        result["holdout"][method] = summary
    gate_rows = [result["holdout"][method]["letterseg_minus_control"]
                 for method in (*METHODS[1:], "lateral_shift_mean")]
    result["gate_passed"] = all(
        row[field]["frames"] >= 5 and row[field]["ci95"][0] > 0
        and row[field]["one_sided_p"] <= 0.05
        for row in gate_rows for field in ("verifier", "label_precision")
    ) and all(result["holdout"][method]["letterseg_minus_control"]["confirmed"]["difference"] > 0
              for method in ("wrong_order", "lateral_shift_mean"))
    write_json(path(".json"), result)
    report(result)


def report(result):
    summary = result["holdout"]
    frames = result["frames"]
    footprints, eligible, anchors = (sum(f[key] for f in frames)
                                     for key in ("footprints", "eligible_right", "raw_anchors"))
    selected = summary["letterseg"]["footprints"]
    wrong_pass = sum(f["selected_wrong_above_half"] for f in frames)
    right_pool_pass = sum(f["trace_above_half_right"] for f in frames)
    wrong_pool_pass = sum(f["trace_above_half_wrong"] for f in frames)
    wrong_pool = sum(f["eligible_wrong"] for f in frames)
    threshold = result["calibration"]["threshold"]
    def number(value):
        return f"{value:.4f}" if value is not None else "—"

    def estimate(row):
        if row["difference"] is None:
            return "—"
        if row["ci95"] is None:
            return f"{row['difference']:+.4f}, n={row['frames']} (descriptive)"
        lo, hi = row["ci95"]
        return f"{row['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}], n={row['frames']}, p={row['one_sided_p']:.3f}"

    rows = [
        "# PHerc0841 paired-acquisition stroke test",
        "",
        f"**Gate {'passed' if result['gate_passed'] else 'failed'}.**",
        "",
        f"{len(frames)} nonoverlapping holdout frames yielded {selected:,} matched 8×8 footprints "
        f"({selected / footprints:.2%} of {footprints:,} valid guarded footprints and "
        f"{selected / eligible:.2%} of {eligible:,} eligible low-confidence right-order footprints). "
        f"The addition is {selected / anchors:.2%} of the {anchors:,} original >= 0.50 Argus anchor footprints.",
        "",
        f"The 0.50 LetterSeg threshold was reached by {right_pool_pass:,}/{eligible:,} "
        f"eligible right-order and {wrong_pool_pass:,}/{wrong_pool:,} eligible wrong-order footprints "
        f"before applying matching quotas. {wrong_pass:,}/{selected:,} matched wrong-order controls "
        "reached that threshold.",
        "",
        f"The Tequila support threshold was {threshold:.4f}, frozen on separate calibration frames. "
        "Means weight frames equally. The shifted result averages four 128-pixel shifts. "
        "The label precision denominator contains only certainty-masked pixels.",
        "",
        "| Proposal ranking | Mean native Tequila | Over calibrated threshold | Team label precision | Certainty-masked pixels (frames) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in (*METHODS, "lateral_shift_mean"):
        row = summary[method]
        rows.append(f"| {method} | {number(row['verifier'])} | {number(row['confirmed'])} | "
                    f"{number(row['label_precision'])} | {row['labelled_pixels']:,.0f} ({row['labelled_frames']}) |")
    rows.extend([
        "",
        "Paired holdout differences (LetterSeg minus comparator). Brackets give 95% frame bootstrap "
        "intervals. The one-sided p-value uses block sign flips. A single informative frame gives "
        "a descriptive difference without an across-frame interval or test.",
        "",
        "| Comparator | Mean native Tequila difference | Team label precision difference |",
        "|---|---:|---:|",
    ])
    for method in (*METHODS[1:], "lateral_shift_mean"):
        delta = summary[method]["letterseg_minus_control"]
        rows.append(f"| {method} | {estimate(delta['verifier'])} | {estimate(delta['label_precision'])} |")
    rows.extend([
        "",
        "See the frozen protocol and machine-readable outputs for frame locations, paired coverage, "
        "overlap with each baseline, calibration, and direction-specific shift controls. Tequila "
        "uses the separate native CT acquisition. The team labels come from the fine acquisition "
        "and were registered to the native map grid. Both scan maps share surface geometry.",
    ])
    path(".md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("trace", "select", "calibrate", "reveal"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    if args.phase == "trace":
        trace(args.threads)
    else:
        {"select": select, "calibrate": calibrate, "reveal": reveal}[args.phase]()
