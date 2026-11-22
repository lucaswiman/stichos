"""Prepare a blinded raw-CT read and hold the published surface-mark key separately."""

import argparse
import json
from collections import Counter

import cv2
import numpy as np
import zarr
from original_crackle_evaluate import baseline
from PIL import Image, ImageDraw
from plane_ssl import ROOT

DATA = ROOT / "data/paris_visible"
REVIEW = DATA / "review"
SOURCE = ROOT / "data/crop_20230702185753_r2/vol_y18432_x12288_12288.npy"
ORIGIN = np.array([18432, 12288])


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def plan(v):
    rng = np.random.default_rng(20261122)
    key = ROOT / "data/T1_labels"
    slices = tuple(slice(int(k // 4), int((k + 12288) // 4)) for k in ORIGIN)
    ink, known = [
        zarr.open_array(key / (k + ".zarr/2"), mode="r")[slices] > 127
        for k in ("inklabels", "supervision")
    ]
    regions = []
    # Nonoverlapping 768² chart regions on a fixed staggered lattice. Retain a 256-voxel guard.
    for y in range(20992, 29185, 1024):
        for x in range(12800, 24001, 1024):
            offset = np.array([y, x]) - ORIGIN
            iy, ix = offset // 4
            a = ink[iy : iy + 192, ix : ix + 192]
            k = known[iy : iy + 192, ix : ix + 192]
            if a.shape != (192, 192) or (a & k).sum() < 500 or (~a & k).sum() < 1000:
                continue
            im = v[52, offset[0] : offset[0] + 768 : 4, offset[1] : offset[1] + 768 : 4]
            if im.shape != (192, 192):
                continue
            solid = cv2.erode(
                (im > 0).astype("uint8"), np.ones((13, 13), np.uint8)
            ).astype(bool)
            ca = (
                cv2.erode((a & k).astype("uint8"), np.ones((5, 5), np.uint8)).astype(
                    bool
                )
                & solid
            )
            cb = (
                cv2.erode((~a & k).astype("uint8"), np.ones((7, 7), np.uint8)).astype(
                    bool
                )
                & solid
            )
            # Interior candidates are fully contained in the region and have measured CT.
            yy, xx = np.mgrid[20:172:4, 20:172:4]
            grid = np.column_stack((yy.ravel(), xx.ravel()))
            pos = grid[ca[tuple(grid.T)]]
            neg = grid[cb[tuple(grid.T)]]
            if len(pos) < 8 or len(neg) < 8:
                continue
            groove = baseline(im.copy())[tuple(neg.T)]
            neg = neg[groove >= np.quantile(groove, 0.6)]
            used = []
            pairs = []
            for p in rng.permutation(pos):
                ds = np.linalg.norm(neg - p, axis=1)
                viable = (ds >= 16) & (ds <= 65)
                if used:
                    prev = np.array(used)
                    if np.min(np.linalg.norm(prev - p, axis=1)) < 18:
                        continue
                    viable &= (
                        np.linalg.norm(neg[:, None] - prev[None], axis=2).min(1) >= 18
                    )
                if viable.any():
                    q = neg[np.flatnonzero(viable)[np.argmin(ds[viable])]]
                    used.extend([p, q])
                    pairs.append([np.array([y, x]) + 4 * u + 2 for u in (p, q)])
                if len(pairs) == 6:
                    break
            if len(pairs) >= 4:
                regions.append((y, x, pairs))
    # Randomly take up to ten eligible regions, then assign blinded site IDs.
    take = rng.permutation(len(regions))[:10]
    entries = []
    for j in take:
        y, x, pairs = regions[j]
        region = f"r{y}_{x}"
        for k, pts in enumerate(pairs):
            for label, pt in zip((1, 0), pts, strict=True):
                entries.append(
                    {
                        "region": region,
                        "pair": f"{region}_{k}",
                        "label": label,
                        "yx": pt.tolist(),
                    }
                )
    if not entries:
        raise ValueError("No eligible measured regions")
    entries = [entries[i] for i in rng.permutation(len(entries))]
    for i, row in enumerate(entries):
        row["site_id"] = f"s{i + 1:03d}"
    dump(DATA / "published_sites.json", entries)
    dump(
        DATA / "candidate_coordinates.json",
        [{k: r[k] for k in ("site_id", "yx", "region", "pair")} for r in entries],
    )
    return entries


def gray(a, outsize):
    lo, hi = np.percentile(a, [2, 99])
    out = np.uint8(np.clip((a.astype(float) - lo) * 255 / max(1, hi - lo), 0, 255))
    return (
        Image.fromarray(out).resize(outsize, Image.Resampling.BILINEAR).convert("RGB")
    )


def panel(v, row):
    y, x = np.array(row["yx"]) - ORIGIN
    r = 72
    patch = np.asarray(v[25:84, y - r : y + r + 1, x - r : x + r + 1])
    im = Image.new("RGB", (450, 150), "white")
    label = ImageDraw.Draw(im)
    label.text((2, 2), row["site_id"], fill="black")
    for j, z in enumerate((44, 52, 60)):
        pic = gray(patch[z - 25], (100, 100))
        mark = ImageDraw.Draw(pic)
        for t in (-1, 1):
            mark.line((50 + t * 5, 50, 50 + t * 9, 50), fill="cyan", width=1)
            mark.line((50, 50 + t * 5, 50, 50 + t * 9), fill="cyan", width=1)
        im.paste(pic, (j * 103, 20))
        label.text((j * 103 + 5, 123), f"layer {z}", fill="black")
    for j, a in enumerate(
        (patch[:, r - 1 : r + 2, :].mean(1), patch[:, :, r - 1 : r + 2].mean(2))
    ):
        pic = gray(a, (140, 56))
        mark = ImageDraw.Draw(pic)
        mark.line((70, 0, 70, 6), fill="cyan")
        mark.line((70, 50, 70, 55), fill="cyan")
        im.paste(pic, (308, 14 + j * 59))
    return im


def magnified_sections(v, entries):
    centers = [np.array(row["yx"]) - ORIGIN for row in entries]
    windows = [v[32:77, y - 30 : y + 30, x - 30 : x + 30] for y, x in centers]
    lo, hi = np.percentile(np.stack(windows), [3, 99.8])
    for start in range(0, len(entries), 12):
        page = Image.new("RGB", (1134, 566), "white")
        ink = ImageDraw.Draw(page)
        for i, (y, x) in enumerate(centers[start : start + 12]):
            volume = np.asarray(v[31:78, y - 38 : y + 39, x - 38 : x + 39], float)
            sx, sy = i % 3 * 378, i // 3 * 141
            ink.text((sx + 2, sy), entries[start + i]["site_id"], fill="black")
            cuts = (volume[:, 37:40, :].mean(1), volume[:, :, 37:40].mean(2))
            for j, cut in enumerate(cuts):
                gray_cut = np.uint8(np.clip((cut - lo) * 255 / (hi - lo), 0, 255))
                pic = (
                    Image.fromarray(gray_cut)
                    .resize((185, 113), Image.Resampling.BILINEAR)
                    .convert("RGB")
                )
                mark = ImageDraw.Draw(pic)
                for xx in (0, 178):
                    mark.line((xx, 56, xx + 6, 56), fill="cyan")
                for yy in (0, 106):
                    mark.line((92, yy, 92, yy + 6), fill="cyan")
                page.paste(pic, (sx + j * 188, sy + 17))
        page.save(REVIEW / f"magnified_{start + 1:03d}.jpg", quality=96)


def audit_readers():
    out = ROOT / "outputs/foundation/paris_visible"

    def load(name):
        return json.loads((out / name).read_text())

    def grades(name):
        return {site: row["label"] for site, row in load(name).items()}

    a, b, c = [
        grades(name)
        for name in ("reader_primary.json", "reader_sol.json", "reader_sol_fine.json")
    ]
    d = load("reader_fine_align.json")["labels"]
    d = {site: "ink" if label == "deposit" else label for site, label in d.items()}
    key = {
        r["site_id"]: r for r in json.loads((DATA / "published_sites.json").read_text())
    }
    accepted = {
        r["site_id"]
        for r in load("registration.json")["rows"]
        if r["status"] == "accepted"
    }
    if set(c) != set(d) or set(a) != set(b) or set(a) != set(key):
        raise ValueError("Mismatched reader or reference site IDs")
    eligible = sorted(set(c) & accepted)

    def tabulate(left, right):
        return {
            state: dict(Counter(right[i] for i in eligible if left[i] == state))
            for state in ("ink", "bare", "?")
        }

    coarse_bare = [i for i in eligible if a[i] == b[i] == "bare"]
    fine_bare = [i for i in eligible if c[i] == d[i] == "bare"]
    common_bare = sorted(set(coarse_bare) & set(fine_bare))
    pairs = {r["pair"] for r in key.values()}
    coarse_matched = [
        p
        for p in sorted(pairs)
        if {a[i] for i in eligible if key[i]["pair"] == p and a[i] == b[i]}
        == {"ink", "bare"}
    ]
    dump(
        out / "reader_agreement.json",
        {
            "both_scans_independent_reading_eligible": eligible,
            "coarse_primary_by_second_reader": tabulate(a, b),
            "fine_sol_by_alignment_reader": tabulate(c, d),
            "coarse_agreed_deposits": [i for i in eligible if a[i] == b[i] == "ink"],
            "fine_agreed_deposits": [i for i in eligible if c[i] == d[i] == "ink"],
            "original_pairs_with_two_concordant_grades": coarse_matched,
            "coarse_agreed_bare": coarse_bare,
            "fine_agreed_bare": fine_bare,
            "all_four_agreed_bare": common_bare,
            "all_four_visibly_bare_with_positive_archived_mark": [
                i for i in common_bare if key[i]["label"] == 1
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-readers",
        action="store_true",
        help="Summarize locked grades after review",
    )
    if parser.parse_args().audit_readers:
        audit_readers()
        return
    REVIEW.mkdir(parents=True, exist_ok=True)
    v = np.load(SOURCE, mmap_mode="r")
    entries = plan(v)
    magnified_sections(v, entries)
    for first in range(0, len(entries), 12):
        sheet = Image.new("RGB", (450 * 3, 150 * 4), "white")
        for k, row in enumerate(entries[first : first + 12]):
            sheet.paste(panel(v, row), (450 * (k % 3), 150 * (k // 3)))
        sheet.save(REVIEW / f"panel_{first + 1:03d}.jpg", quality=95)
    print("regions", len({r["region"] for r in entries}), "sites", len(entries))


if __name__ == "__main__":
    main()
