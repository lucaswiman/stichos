"""Secondary PHerc0841 nearby matching with a frozen match phase before outcome scoring."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_stroke as paired


PREFIX = paired.OUTPUT / "pair_stroke_local"
MIN_PX, MAX_PX = 16, 128
BINS = np.arange(5, 51) / 100
METHOD = ("Within each holdout frame, match each LetterSeg proposal to an eligible 8×8 control "
          "with a LetterSeg score below 0.50 and the same 0.01-wide fine Argus confidence bin. "
          "Require 16 to 128 pixels of Euclidean separation and use the nearest free control. "
          "Process primary proposals first, then all remaining prequota proposals. Process each "
          "group in row-major order and use row-major order for distance ties. Matching uses "
          "each control once per frame. Both coordinates use the primary guarded support and "
          "64-pixel proximity to fine Argus confidence anchors.")


def path(suffix):
    return PREFIX.with_name(PREFIX.name + suffix)


def match():
    info, items = paired.read_selection()
    raw, valid = paired.maps()
    traces = np.load(paired.path("_traces.npz"))["scores"]
    primary = items["letterseg"]
    proposed_coords, control_coords, is_primary = [], [], []
    diagnostics = []

    for i, frame in enumerate(info["frames"]):
        if frame["split"] != "holdout":
            continue
        mask = paired.tile(valid, frame)
        raw_conf = paired.group_mean(paired.tile(raw[0], frame) * mask)
        anchor = raw_conf >= 0.5
        nearby = distance_transform_edt(~anchor) <= 64 / paired.SIDE if anchor.any() else anchor
        eligible = paired.support(mask) & nearby & (raw_conf >= 0.05) & (raw_conf < 0.5)
        proposed = eligible & (traces[i, 0] >= 0.5)
        controls = eligible & ~proposed
        bins = np.searchsorted(BINS, raw_conf, side="right")
        rows, cols = np.indices(proposed.shape)
        first = primary[primary[:, 0] == i, 1:]
        primary_mask = np.zeros_like(proposed)
        row0, col0 = (first - [frame["y"], frame["x"]]).T // paired.SIDE
        primary_mask[row0, col0] = True
        assert np.all(proposed[primary_mask])
        assert len(first) == frame["selected"] and int(proposed.sum()) == frame["trace_above_half_right"]

        matched_primary = matched_all = 0
        for mask_to_match in (primary_mask, proposed & ~primary_mask):
            for y, x in np.argwhere(mask_to_match):
                dist_sq = ((rows - y) ** 2 + (cols - x) ** 2) * paired.SIDE ** 2
                keep = (controls & (bins == bins[y, x])
                        & (dist_sq >= MIN_PX ** 2) & (dist_sq <= MAX_PX ** 2))
                if not keep.any():
                    continue
                cy, cx = np.unravel_index(np.where(keep, dist_sq, np.inf).argmin(), keep.shape)
                controls[cy, cx] = False
                proposed_coords.append((i, frame["y"] + y * paired.SIDE, frame["x"] + x * paired.SIDE))
                control_coords.append((i, frame["y"] + cy * paired.SIDE, frame["x"] + cx * paired.SIDE))
                selected = bool(primary_mask[y, x])
                is_primary.append(selected)
                matched_primary += selected
                matched_all += 1
        diagnostics.append(dict(index=i, row=frame["row"], col=frame["col"],
                                primary=int(primary_mask.sum()), prequota=int(proposed.sum()),
                                matched_primary=matched_primary, matched_prequota=matched_all))

    expected = dict(proposal=np.asarray(proposed_coords, dtype=np.int32).reshape(-1, 3),
                    control=np.asarray(control_coords, dtype=np.int32).reshape(-1, 3),
                    primary=np.asarray(is_primary, dtype=bool))
    np.savez_compressed(path("_matches.npz"), **expected)
    paired.write_json(path("_matches.json"), dict(
        method=METHOD, frames=diagnostics, primary_selection_sha256=info["selection_sha256"],
        primary_trace_sha256=info["trace_sha256"], matching_sha256=paired.digest(path("_matches.npz"))))
    print(f"Matched {sum(is_primary)} primary and {len(is_primary)} total holdout pairs.")


def evaluate():
    info = json.loads(path("_matches.json").read_text())
    if info["matching_sha256"] != paired.digest(path("_matches.npz")):
        raise ValueError("Frozen matching file does not match its manifest")
    m = np.load(path("_matches.npz"))
    proposed, control = m["proposal"], m["control"]
    assert len(np.unique(control, axis=0)) == len(control)
    assert len(np.unique(proposed, axis=0)) == len(proposed)
    assert not set(map(tuple, proposed)) & set(map(tuple, control))
    assert np.array_equal(proposed[:, 0], control[:, 0])
    distance = np.linalg.norm(proposed[:, 1:] - control[:, 1:], axis=1)
    assert np.all((distance >= MIN_PX) & (distance <= MAX_PX))

    verifier, origin = paired.native_scores()
    labels = np.load(paired.DATA / "lab96.npy", mmap_mode="r")
    certainty = np.load(paired.DATA / "mask96.npy", mmap_mode="r")
    raw = np.load(paired.DATA / "maps/argus256_fine_up.npy", mmap_mode="r")
    ta, tb = [paired.pixels(coords, verifier, origin).mean((1, 2), dtype=np.float32)
              for coords in (proposed, control)]
    ra, rb = [paired.pixels(coords, raw).mean((1, 2), dtype=np.float32)
              for coords in (proposed, control)]
    assert np.array_equal(np.searchsorted(BINS, ra), np.searchsorted(BINS, rb))
    assert np.max(np.abs(ra - rb)) < 0.01
    labelled = paired.pixels(proposed, certainty) & paired.pixels(control, certainty)
    la = (paired.pixels(proposed, labels) > 0.5) & labelled
    lb = (paired.pixels(control, labels) > 0.5) & labelled
    result = dict(method=info["method"], matching_sha256=info["matching_sha256"], cohorts={})

    for cohort, keep in (("primary", m["primary"]), ("prequota", np.ones(len(ta), bool))):
        frame_rows = []
        for frame in info["frames"]:
            select = keep & (proposed[:, 0] == frame["index"])
            count = int(labelled[select].sum())
            frame_rows.append(dict(
                row=frame["row"], col=frame["col"], available=frame[cohort], matched=int(select.sum()),
                tequila_proposed=float(ta[select].mean()) if select.any() else None,
                tequila_control=float(tb[select].mean()) if select.any() else None,
                labelled_pixels_per_arm=count,
                label_proposed=float(la[select].sum() / count) if count else None,
                label_control=float(lb[select].sum() / count) if count else None,
            ))
        stats = {
            family: paired.paired([r[f"{family}_proposed"] for r in frame_rows],
                                  [r[f"{family}_control"] for r in frame_rows])
            for family in ("tequila", "label")
        }
        result["cohorts"][cohort] = dict(
            available=sum(f[cohort] for f in info["frames"]), matched=int(keep.sum()),
            distance_px=np.quantile(distance[keep], [0, 0.5, 0.9, 1]).tolist(),
            mean_abs_argus_difference=float(np.abs(ra[keep] - rb[keep]).mean()),
            mean_argus_proposed_minus_control=float((ra[keep] - rb[keep]).mean()),
            labelled_pixels_per_arm=int(labelled[keep].sum()),
            jointly_labelled_pairs=int(labelled[keep].any((1, 2)).sum()),
            stats=stats, frames=frame_rows,
        )
    paired.write_json(path(".json"), result)
    report(result)


def estimate(row):
    if row["difference"] is None:
        return "—"
    point = f"{row['difference']:+.4f}"
    if row["ci95"] is None:
        return f"{point}, n={row['frames']} (descriptive)"
    lo, hi = row["ci95"]
    return f"{point} [{lo:+.4f}, {hi:+.4f}], n={row['frames']}, p={row['one_sided_p']:.3f}"


def report(result):
    lines = [
        "# PHerc0841 nearby confidence-matched sensitivity check",
        "",
        "This secondary check was specified after the primary analysis. The pair list was frozen "
        "before reading native Tequila scores or label coverage for these pairs. The broader "
        "cohort includes the primary matched pairs.",
        "",
        result["method"],
        "",
        "| Holdout proposals | Sites matched | Distance px, min / median / 90th / max | Mean absolute Argus difference |",
        "|---|---:|---:|---:|",
    ]
    for key, r in result["cohorts"].items():
        distance = " / ".join(f"{v:.1f}" for v in r["distance_px"])
        lines.append(f"| {key} | {r['matched']:,}/{r['available']:,} ({r['matched'] / r['available']:.1%}) | "
                     f"{distance} | {r['mean_abs_argus_difference']:.4f} |")
    lines.extend([
        "",
        "Differences subtract the nearby control and weight each informative frame equally. "
        "Label precision uses only pixel offsets within the 8×8 square covered by the certainty "
        "mask on both sides of each pair. Brackets give 95% paired frame bootstrap intervals and "
        "p-values use one-sided block sign flips.",
        "",
        "| Holdout proposals | Native Tequila difference | Team label precision difference | Jointly labelled pairs (pixels per arm) |",
        "|---|---:|---:|---:|",
    ])
    for key, r in result["cohorts"].items():
        lines.append(f"| {key} | {estimate(r['stats']['tequila'])} | {estimate(r['stats']['label'])} | "
                     f"{r['jointly_labelled_pairs']:,} ({r['labelled_pixels_per_arm']:,}) |")
    path(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("match", "evaluate"))
    {"match": match, "evaluate": evaluate}[parser.parse_args().phase]()
