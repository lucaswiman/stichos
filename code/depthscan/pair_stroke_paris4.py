"""Evaluate frozen local proposals against the registered Paris 4 volumetric ink projection."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_stroke as paired

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


ROOT = paired.ROOT
PREFIX = paired.OUTPUT / "pair_stroke_paris4"
PILOT = ROOT / "outputs/scorer_loss/pilot"
CANONICAL = ROOT / "outputs/pred_20230702185753_big_y3584_x14336_12288.png"
WEAK = ROOT / "outputs/scorer_loss/wtl/P0_r1.npy"
CT = PILOT / "s1_ds4_16pl.npy"
LABELS = PILOT / "s1_ds4_lab.npz"
PROJECTION = ROOT / "outputs/scoring_eval/T1/ink3d_L0.npy"
Y0, X0, SIZE = 896, 3584, 3072
NEAR_SHIFTS = tuple((y // 8, x // 8) for y, x in paired.SHIFTS)
METHODS = ("letterseg", "raw_ct", *(f"gaussian_{sigma}" for sigma in paired.SIGMAS))


def path(suffix):
    return PREFIX.with_name(PREFIX.name + suffix)


def propose(threads):
    import torch
    import torch.nn.functional as F

    for directory in ("letters_truth", "scoring_eval/hw"):
        sys.path.insert(0, str(ROOT / "code" / directory))
    import letterseg
    import pages

    torch.set_num_threads(threads)
    net = letterseg.LetterSeg(load=False)
    net.load_state_dict(torch.load(paired.CHECKPOINT, map_location="cpu", weights_only=True))
    net.eval()
    strong = cv2.resize(cv2.imread(str(CANONICAL), 0), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    weak = np.load(WEAK).astype(np.float32)
    maps = (strong.astype(np.float32) / 255, weak)
    valid = np.load(CT, mmap_mode="r").max(-1) > 0
    layout = [{k: v for k, v in f.items() if k != "split"} for f in paired.frames(valid)]
    scores = [[], []]
    with torch.inference_mode():
        for frame in layout:
            mask = paired.tile(valid, frame)
            images = np.stack([paired.tile(image, frame) * mask for image in maps])
            pooled = F.adaptive_avg_pool2d(torch.from_numpy(images)[:, None], 192)
            ranked = pages.soft_rank(pooled)
            prediction = net(torch.cat([ranked, ranked.flip(-1)]))[0].sigmoid()
            prediction = (prediction[:2] + prediction[2:].flip(-1)) / 2
            trace = F.interpolate(prediction, size=paired.TILE, mode="bilinear", align_corners=False)
            for i, image in enumerate(images):
                confidence = paired.group_mean(image)
                smooth = []
                for sigma in paired.SIGMAS:
                    numerator = cv2.GaussianBlur(image, (0, 0), sigma)
                    denominator = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
                    smooth.append(paired.group_mean(numerator / np.maximum(denominator, 1e-6)))
                scores[i].append(np.stack([paired.group_mean(trace[i, 0].numpy()), confidence, *smooth]))
            print(f"Traced Paris 4 frame at {frame['y']}, {frame['x']}", flush=True)
    np.savez_compressed(path("_ranks.npz"), strong=scores[0], weak=scores[1], valid=valid)
    sources = (paired.CHECKPOINT, CANONICAL, WEAK, CT, Path(__file__).resolve(), path("_protocol.md"))
    paired.write_json(path("_ranks.json"), dict(
        frames=layout, rank_sha256=paired.digest(path("_ranks.npz")),
        sources={str(p.relative_to(ROOT)): paired.digest(p) for p in sources},
    ))


def projected_scores():
    image = np.load(PROJECTION, mmap_mode="r")[Y0:Y0 + SIZE, X0:X0 + SIZE]
    support = cv2.blur((image > 0).astype(np.float32), (33, 33)) > 0.3
    return image.astype(np.float32) / 255, support


def average(outcomes):
    values = [x for x in outcomes if x is not None]
    return float(np.mean(values)) if values else None


def location(projection, layout, eligible, offsets=paired.SHIFTS):
    def tile_mean(shift):
        image = np.roll(projection, (-shift[0], -shift[1]), axis=(0, 1))
        return paired.group_mean(paired.tile(image, layout))
    aligned = average(tile_mean((0, 0))[eligible])
    shifted = average([average(tile_mean(shift)[eligible]) for shift in offsets])
    return dict(aligned=aligned, shifted=shifted, footprints=int(eligible.sum()))


def compare(input_scores, support, projection, frame):
    anchor = input_scores[1] >= 0.50
    near = distance_transform_edt(~anchor) <= 64 / paired.SIDE if anchor.any() else anchor
    eligible = support & near & (input_scores[1] >= 0.05) & (input_scores[1] < 0.50)
    bins = np.searchsorted(np.arange(5, 51) / 100, input_scores[1], side="right")
    masks = {method: np.zeros(eligible.size, bool) for method in METHODS}
    for conf_bin in range(1, 46):
        pool = np.flatnonzero((eligible & (bins == conf_bin)).ravel())
        letter_pool = pool[input_scores[0].ravel()[pool] >= 0.50]
        budget = min(len(pool) // 10, len(letter_pool))
        for i, method in enumerate(METHODS):
            candidates = letter_pool if method == "letterseg" else pool
            rank = np.argsort(-input_scores[i].ravel()[candidates], kind="stable")[:budget]
            masks[method][candidates[rank]] = True

    rows = {}
    for method, mask in masks.items():
        rows[method] = location(projection, frame, mask.reshape(eligible.shape))
    return dict(
        scores=rows, eligible=int(eligible.sum()), supported=int(support.sum()),
        anchors=int((anchor & support).sum()), trace_above_half=int((eligible & (input_scores[0] >= 0.5)).sum()),
    )


def evaluate():
    import json

    info = json.loads(path("_ranks.json").read_text())
    if paired.digest(path("_ranks.npz")) != info["rank_sha256"]:
        raise ValueError("Rank file does not match the frozen manifest")
    arrays = np.load(path("_ranks.npz"))
    projection, valid = projected_scores()
    valid &= arrays["valid"]
    labels = np.load(LABELS)
    ink, certainty = labels["ink"], labels["sup"]
    scores = {k: arrays[k] for k in ("strong", "weak")}
    rows = []
    for i, frame in enumerate(info["frames"]):
        valid_tile = paired.tile(valid, frame)
        support = paired.support(valid_tile)
        stroke = (paired.group_mean(paired.tile(ink, frame)) >= 0.5
                  ) & (paired.group_mean(paired.tile(certainty, frame)) == 1)
        near_support = support.copy()
        whole = paired.group_mean(valid_tile) == 1
        for dy, dx in NEAR_SHIFTS:
            near_support &= np.roll(whole, (-dy // paired.SIDE, -dx // paired.SIDE), axis=(0, 1))
        rows.append(frame | dict(
            inputs={k: compare(v[i], support, projection, frame) for k, v in scores.items()},
            annotated_strokes_128=location(projection, frame, stroke & support),
            annotated_strokes_16=location(projection, frame, stroke & near_support, NEAR_SHIFTS),
        ))
    report = dict(frames=rows, projection_sha256=paired.digest(PROJECTION),
                  ranks_sha256=info["rank_sha256"], controls={}, results={})
    for shift in (16, 128):
        measurements = [r[f"annotated_strokes_{shift}"] for r in rows]
        a = [r["aligned"] for r in measurements]
        b = [r["shifted"] for r in measurements]
        report["controls"][shift] = dict(
            aligned=average(a), shifted=average(b), difference=paired.paired(a, b),
            footprints=sum(r["footprints"] for r in measurements),
        )
    for arm in scores:
        blocks = [r["inputs"][arm] for r in rows]
        methods = {m: [r["scores"][m]["aligned"] for r in blocks] for m in METHODS}
        methods["lateral_shift"] = [r["scores"]["letterseg"]["shifted"] for r in blocks]
        report["results"][arm] = dict(
            eligible=sum(b["eligible"] for b in blocks),
            supported=sum(b["supported"] for b in blocks),
            anchors=sum(b["anchors"] for b in blocks),
            trace_above_half=sum(b["trace_above_half"] for b in blocks),
            selected=sum(b["scores"]["letterseg"]["footprints"] for b in blocks),
            means={key: average(values) for key, values in methods.items()},
            differences={key: paired.paired(methods["letterseg"], values)
                         for key, values in methods.items() if key != "letterseg"},
        )
    paired.write_json(path(".json"), report)
    render(report)


def render(report):
    def effect(row):
        if not row["frames"]:
            return "—"
        if row["ci95"] is None:
            return f"{row['difference']:+.4f}, n={row['frames']} (descriptive)"
        lo, hi = row["ci95"]
        return f"{row['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}], n={row['frames']}, p={row['one_sided_p']:.3f}"

    lines = [
        "# Paris 4 3D-ink localization positive control",
        "",
        "Mean scores use the registered 3D model projection from the same acquisition. The benchmark "
        "covers only its supported footprint. The two proposal inputs are the canonical CT map and a "
        "weak CT map trained on three other scrolls. Frozen LetterSeg used other Scroll 1 regions as "
        "background. Its recorded training crops are spatially disjoint from the region 1 crop. The "
        "published 3D model used surface supervision "
        "including Paris 4 and guidance from expert-seeded DINO features of visible deposits. Exact "
        "training overlap at this crop is unknown. [Published 3D model methods, Fig. 2 and Supplementary Table 4]"
        "(https://scrollprize.org/pdf/main.pdf).",
        "",
        "At team-annotated stroke positions the 3D projection gave the following aligned versus shifted support.",
        "",
        "| Axial displacement | Footprints | Aligned | Shifted | Aligned minus shifted (95% interval) |",
        "|---|---:|---:|---:|---|",
    ]
    for shift, r in report["controls"].items():
        lines.append(f"| {shift} px | {r['footprints']:,} | {r['aligned']:.4f} | {r['shifted']:.4f} | {effect(r['difference'])} |")
    for arm, r in report["results"].items():
        lines.extend([
            "", f"## {arm.capitalize()} CT map", "",
            f"LetterSeg proposed {r['selected']:,} footprints, {r['selected'] / r['supported']:.2%} "
            f"of {r['supported']:,} supported guarded footprints and "
            f"{r['selected'] / r['eligible']:.2%} of {r['eligible']:,} eligible footprints. "
            f"{r['trace_above_half']:,} reached the 0.50 LetterSeg threshold before matching quota.",
            "",
            "| Method | Mean 3D projection | LetterSeg minus method (95% interval) |",
            "|---|---:|---|",
        ])
        for method, value in r["means"].items():
            d = effect(r["differences"][method]) if method != "letterseg" else "—"
            lines.append(f"| {method} | {value:.4f} | {d} |")
    lines.extend([
        "", "The aligned projection supported the annotated strokes, while LetterSeg additions scored "
        "below raw CT in both inputs and below smoothing in the weak input.",
        "", "The p-values are one-sided paired sign flips across nonoverlapping frames. The projection "
        "compares 3D ink localization on the same CT acquisition. The team labels calibrate the "
        "registered-versus-shifted control and may have been model-assisted.",
    ])
    path(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("propose", "evaluate"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)
    if args.phase == "propose":
        propose(args.threads)
    else:
        evaluate()
