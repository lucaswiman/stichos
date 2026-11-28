"""Build the lucaswiman.github.io-styled blog post (`site/index.html`), interactive
whole-scroll 3-model pan/zoom explorer (`site/viewer/index.html` using compact grayscale
WebP maps), and per-scroll downloadable PDFs (`site/pdfs/<Scroll>.pdf`) from downloaded
AWS S3 full-scroll decode outputs (`outputs/s3_full_decode_v1/`).

Does NOT copy raw density maps (`maps_u8.npz`, 7.07 GB) into `site/`.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import re
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
INFERNO_LUT = (matplotlib.colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255.0).astype(np.uint8)
# Exact label provenance in Prognos SFT (all 14 scrolls contributed unlabeled raw CT during SSL pretraining)
HUMAN_LABELED_SCROLLS = {"PHerc0814", "PHerc0009B", "PHerc0841", "PHerc1447"}
PSEUDO_ONLY_SCROLLS = {"PHerc0139", "PHerc0172", "PHerc0343P", "PHerc0500P2"}
STRICT_ZERO_LABEL_SCROLLS = {"PHerc0211", "PHerc0306B", "PHerc0343", "PHerc0800", "PHerc1667"}


def _provenance_info(scroll: str) -> tuple[int, str]:
    """Return (sort_rank, short_label) putting strictly zero-label scrolls first and Scroll 1 last."""
    if scroll in STRICT_ZERO_LABEL_SCROLLS:
        return 0, "zero-label"
    if scroll in PSEUDO_ONLY_SCROLLS:
        return 1, "pseudo-only"
    if scroll in HUMAN_LABELED_SCROLLS:
        return 2, "human-lbl"
    return 3, "Scroll 1"


def fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}" if unit in ("GB", "TB") else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{n} B"


def _load_font(size: int, bold: bool = False):
    cands = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for fp in cands:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def write_jpeg_pdf(jpeg_pages: list[tuple[bytes, int, int]], out_fp: Path, grayscale: bool = True) -> None:
    """Write a compact standards-compliant PDF embedding raw JPEG pages directly via /DCTDecode."""
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    n = len(jpeg_pages)
    cs = "/DeviceGray" if grayscale else "/DeviceRGB"
    objs: list[bytes] = []
    kids = " ".join(f"{5 + 3 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode("ascii"))

    for i, (jpg_bytes, w, h) in enumerate(jpeg_pages):
        img_id = 3 + 3 * i
        cnt_id = 4 + 3 * i
        pt_w = 792.0
        pt_h = round(pt_w * (h / max(w, 1)), 2)
        img_obj = (
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} "
            f"/ColorSpace {cs} /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg_bytes)} >>\nstream\n"
        ).encode("ascii") + jpg_bytes + b"\nendstream"
        stream = f"q {pt_w:.2f} 0 0 {pt_h:.2f} 0 0 cm /Im0 Do Q".encode("ascii")
        cnt_obj = f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pt_w:.2f} {pt_h:.2f}] "
            f"/Resources << /XObject << /Im0 {img_id} 0 R >> >> /Contents {cnt_id} 0 R >>"
        ).encode("ascii")
        objs.extend([img_obj, cnt_obj, page_obj])

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, body in enumerate(objs, 1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    out_fp.write_bytes(buf)


def _pil_to_jpg_bytes(im: Image.Image, quality: int = 78) -> tuple[bytes, int, int]:
    bio = io.BytesIO()
    im.save(bio, format="JPEG", quality=quality, optimize=True)
    return bio.getvalue(), im.width, im.height


def _fit_box_gray(gray: np.ndarray, box_w: int, box_h: int) -> tuple[Image.Image, float, int, int]:
    h, w = gray.shape[:2]
    sc = min(box_w / max(w, 1), box_h / max(h, 1))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    return Image.fromarray(resized, mode="L"), sc, ox, oy


def _ink_bw(prob_u8: np.ndarray, valid_u8: np.ndarray | None = None) -> np.ndarray:
    """Black ink on white papyrus background (light gray outside valid mask)."""
    out = (255 - prob_u8).astype(np.uint8)
    if valid_u8 is not None:
        out[valid_u8 == 0] = 242
    return out


def _spatial_sort_info(s: dict) -> tuple[tuple[int, int, str], str]:
    """Extract physical wrap / document ordering key and human-readable wrap label from S3 segment path."""
    src = str(s.get("source_meta", {}).get("source", ""))
    seg_dir = src.split("/segments/")[1].split("/")[0] if "/segments/" in src else s.get("gid", "")
    m_w = re.search(r"(?:^|[-_])w(\d+)", seg_dir)
    if m_w:
        wn = int(m_w.group(1))
        return (0, wn, s["gid"]), f"w{wn:03d}"
    m_off = re.search(r"--(\d+)_b\d+", seg_dir)
    if m_off:
        # e.g. --5_b2, --4_b2, --3_b2 -> -5, -4, -3
        on = -int(m_off.group(1))
        return (1, on, s["gid"]), f"off{on:+d}"
    m_gen = re.search(r"gen_(\d+)", seg_dir)
    if m_gen:
        gn = int(m_gen.group(1))
        return (2, gn, s["gid"]), f"gen{gn:05d}"
    return (3, 0, s["gid"]), ""


def build_scroll_pdf(scroll: str, segs: list[dict], seg_root: Path, out_fp: Path) -> None:
    """Render a compact black-and-white (/DeviceGray) landscape per-scroll PDF:
    cover index + 1 page per segment in spatial/wrap document order with dark carbon ink on white."""
    pw, ph = 1600, 1040
    bg = 255
    hdr_bg = 244
    stripe_bg = 248
    border = 180
    black = 15
    dark = 45
    muted = 105

    f_title = _load_font(34, bold=True)
    f_h2 = _load_font(22, bold=True)
    f_body = _load_font(17, bold=False)
    f_mono = _load_font(16, bold=False)
    f_small = _load_font(14, bold=False)

    # Order segments in spatial/wrap document order (w001 -> w002 -> ..., else gen/GID)
    ordered = sorted(segs, key=lambda s: _spatial_sort_info(s)[0])
    has_wraps = any(_spatial_sort_info(s)[1] for s in ordered)
    order_desc = (
        "Pages are ordered in scroll wrap / spatial sequence (e.g. w025 -> w026 -> ...) for continuous reading."
        if has_wraps
        else "Pages are ordered in segment ID sequence for continuous browsing."
    )

    pages: list[tuple[bytes, int, int]] = []

    # --- Page 1: Scroll Cover & Document Index ---
    cov = Image.new("L", (pw, ph), bg)
    dr = ImageDraw.Draw(cov)
    dr.rectangle([0, 0, pw, 92], fill=hdr_bg)
    dr.line([0, 92, pw, 92], fill=border, width=2)
    if scroll in HUMAN_LABELED_SCROLLS:
        kind = "Human ink labels included in Prognos training"
    elif scroll in PSEUDO_ONLY_SCROLLS:
        kind = "Dense reader-v2 pseudo-labels only in Prognos training (zero human labels)"
    elif scroll == "PHercParis4":
        kind = "Scroll 1 (zero labels in our Prognos training pack)"
    else:
        kind = "Zero labels of any kind in Prognos training (unlabeled raw CT pretraining only)"
    dr.text((48, 22), f"{scroll}  —  Decoded Scroll Folio (argus-v3)", fill=black, font=f_title)
    dr.text((48, 65), f"{kind}  |  Full-page black-ink-on-white argus-v3 plates at Stichos-ranged Z-depth", fill=muted, font=f_small)

    tot_cm2 = sum(float(s["source_meta"]["area_cm2"]) for s in ordered)
    n_pos = sum(1 for s in ordered if (s["metrics"]["argus"].get("ls_max") or -1) >= 0.08)
    best_ls = max((float(s["metrics"]["argus"].get("ls_max") or -1) for s in ordered), default=0.0)
    dr.text(
        (48, 118),
        f"Segments: {len(ordered)}   |   Valid area: {tot_cm2:.1f} cm²   |   "
        f"Segments argus-v3 Stichos >= +0.08: {n_pos}   |   Peak argus-v3 Stichos: {best_ls:+.3f}",
        fill=black,
        font=f_h2,
    )
    # Highlight top-5 argus-v3 Stichos text pages (Page 1 is cover, so segment idx=1..N lives on p.(idx+1)!)
    ranked_pages = sorted(
        [(idx + 1, _spatial_sort_info(s)[1] or s["gid"][-6:], float(s["metrics"]["argus"].get("ls_max") or -9.0)) for idx, s in enumerate(ordered, 1)],
        key=lambda t: t[2],
        reverse=True,
    )
    top_hits_str = ", ".join(f"p.{p} ({lbl}, Stichos {sc:+.2f})" for p, lbl, sc in ranked_pages[:5] if sc >= 0.05)
    dr.text((48, 154), f"Black ink on white papyrus (unobstructed argus-v3 hero plates). {order_desc}", fill=dark, font=f_body)
    if top_hits_str:
        dr.text((48, 179), f"Strongest argus-v3 Stichos pages: {top_hits_str}", fill=black, font=f_small)

    y0 = 208
    dr.rectangle([48, y0, pw - 48, y0 + 34], fill=232, outline=border)
    cols = [(64, "Page"), (140, "Wrap / Segment"), (445, "Area"), (565, "Optimal Z / Polarity"), (870, "argus-v3 (max)"), (1135, "Prognos (max)"), (1415, "Frames")]
    for cx, ct in cols:
        dr.text((cx, y0 + 8), ct, fill=black, font=f_small)
    y = y0 + 38
    for idx, s in enumerate(ordered[:22], 1):
        mo, ma = s["metrics"]["ours"], s["metrics"]["argus"]
        d = s["depth_selection"]
        _, wlbl = _spatial_sort_info(s)
        seg_disp = f"{wlbl}  {s['gid']}" if wlbl else s["gid"]
        if idx % 2 == 0:
            dr.rectangle([48, y, pw - 48, y + 32], fill=stripe_bg)
        vals = [
            f"p.{idx + 1}",
            seg_disp,
            f"{s['source_meta']['area_cm2']:.1f} cm²",
            f"z0={d['best_z0']} ({d['offset_um']:+.0f} um, {d['best_order']})",
            f"{ma['ls_mean']:+.3f} ({ma['ls_max']:+.3f})" if ma["n_frames"] else "n/a",
            f"{mo['ls_mean']:+.3f} ({mo['ls_max']:+.3f})" if mo["n_frames"] else "n/a",
            str(ma["n_frames"]),
        ]
        for (cx, _), v in zip(cols, vals):
            dr.text((cx, y + 7), v, fill=black if cx == 870 else dark, font=f_mono)
        y += 32
    if len(ordered) > 22:
        dr.text((48, y + 10), f"... plus {len(ordered) - 22} additional segments on pages 24–{len(ordered) + 1} (continuing in spatial/wrap sequence).", fill=muted, font=f_small)

    dr.text((48, ph - 34), "CT source: Vesuvius Challenge Open Data (CC BY-NC). Generated by code/viz/build_s3_decode_site.py.", fill=muted, font=f_small)
    pages.append(_pil_to_jpg_bytes(cov, quality=78))

    # --- Pages 2..N+1: Clean Full-Page Decoded Scroll Image per Segment (argus-v3, black ink on white) ---
    for idx, s in enumerate(ordered, 1):
        sid, gid = s["scroll"], s["gid"]
        _, wlbl = _spatial_sort_info(s)
        npz_fp = seg_root / sid / gid / "maps_u8.npz"
        if not npz_fp.exists():
            continue
        with np.load(npz_fp) as z:
            val_u8 = z["valid"] if "valid" in z else None
            p_arg = _ink_bw(z["argus"], val_u8)

        ma = s["metrics"]["argus"]
        d = s["depth_selection"]

        # Fit segment cleanly into a high-res page matching its natural aspect ratio (max 2200 px long side)
        sh_h, sh_w = p_arg.shape[:2]
        max_side = 2200
        sc = min(1.0, max_side / max(sh_h, sh_w, 1))
        iw = max(800, int(round(sh_w * sc)))
        ih = max(480, int(round(sh_h * sc)))
        # Keep page width at least 1100 px so the minimal 1-line header never clips
        pad = 24
        hdr_h = 46
        page_w = max(1100, iw + 2 * pad)
        page_h = hdr_h + ih + 2 * pad

        pg = Image.new("L", (page_w, page_h), bg)
        dr = ImageDraw.Draw(pg)
        dr.rectangle([0, 0, page_w, hdr_h], fill=hdr_bg)
        dr.line([0, hdr_h, page_w, hdr_h], fill=border, width=1)
        hdr_left = f"{sid} / {wlbl} ({gid})  —  p.{idx + 1} of {len(ordered) + 1}" if wlbl else f"{sid} / {gid}  —  p.{idx + 1} of {len(ordered) + 1}"
        hdr_right = (
            f"{s['source_meta']['area_cm2']:.1f} cm²  |  z0={d['best_z0']} ({d['offset_um']:+.0f} um, {d['best_order']})  |  Stichos {ma['ls_max']:+.2f}"
            if ma["n_frames"]
            else f"{s['source_meta']['area_cm2']:.1f} cm²  |  z0={d['best_z0']} ({d['offset_um']:+.0f} um, {d['best_order']})"
        )
        dr.text((pad, 13), hdr_left, fill=black, font=f_body)
        rw = int(dr.textlength(hdr_right, font=f_small))
        dr.text((page_w - pad - rw, 15), hdr_right, fill=muted, font=f_small)

        im_arg = Image.fromarray(
            cv2.resize(p_arg, (iw, ih), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR),
            mode="L",
        )
        ox = (page_w - iw) // 2
        oy = hdr_h + pad
        pg.paste(im_arg, (ox, oy))

        pages.append(_pil_to_jpg_bytes(pg, quality=80))

    write_jpeg_pdf(pages, out_fp, grayscale=True)


def render_bw_excerpt(summary: dict, seg_root: Path, dst_fp: Path) -> None:
    """Render a crisp B&W 2-model + top-2 zoom excerpt JPEG (argus-v3 | Prognos) for the progress report."""
    sid, gid = summary["scroll"], summary["gid"]
    _, wlbl = _spatial_sort_info(summary)
    npz_fp = seg_root / sid / gid / "maps_u8.npz"
    with np.load(npz_fp) as z:
        val_u8 = z["valid"] if "valid" in z else None
        p_arg = _ink_bw(z["argus"], val_u8)
        p_ours = _ink_bw(z["ours"], val_u8)

    mo, ma = summary["metrics"]["ours"], summary["metrics"]["argus"]
    d = summary["depth_selection"]
    top_f = ma.get("top_frames", [])[:2]

    pw = 1560
    row0_h = 540
    zoom_h = 380
    n_zoom = len(top_f)
    ph = 68 + row0_h + 30 + n_zoom * (zoom_h + 36) + 12

    pg = Image.new("L", (pw, ph), 255)
    dr = ImageDraw.Draw(pg)
    f_h2 = _load_font(20, bold=True)
    f_sm = _load_font(14, bold=False)

    dr.rectangle([0, 0, pw, 54], fill=244)
    dr.line([0, 54, pw, 54], fill=180, width=2)
    title = f"{sid} / {wlbl} ({gid})" if wlbl else f"{sid} / {gid}"
    dr.text((22, 8), title, fill=15, font=f_h2)
    dr.text(
        (22, 33),
        f"z0={d['best_z0']} ({d['offset_um']:+.0f} um, {d['best_order']})  |  "
        f"Stichos max: argus-v3 {ma['ls_max']:+.3f}, Prognos {mo['ls_max']:+.3f}",
        fill=55,
        font=f_sm,
    )

    col_w = 746
    xs = [22, 22 + col_w + 24]
    labels = [
        f"argus-v3 (Stichos mean {ma['ls_mean']:+.3f}, max {ma['ls_max']:+.3f})",
        f"Prognos (Stichos mean {mo['ls_mean']:+.3f}, max {mo['ls_max']:+.3f})",
    ]
    for ci, (arr, lab) in enumerate(zip((p_arg, p_ours), labels)):
        x0 = xs[ci]
        dr.text((x0, 62), lab, fill=15, font=f_sm)
        dr.rectangle([x0 - 1, 83, x0 + col_w + 1, 83 + row0_h + 2], fill=242, outline=180)
        im_c, sc, ox, oy = _fit_box_gray(arr, col_w, row0_h)
        pg.paste(im_c, (x0 + ox, 84 + oy))
        for fi, fr in enumerate(top_f):
            bx = x0 + ox + int(round(fr["x"] * sc))
            by = 84 + oy + int(round(fr["y"] * sc))
            bs = max(8, int(round(1024 * sc)))
            dr.rectangle([bx, by, bx + bs, by + bs], outline=15, width=2)
            dr.rectangle([bx, max(86, by - 17), bx + 32, max(86, by - 17) + 16], fill=255, outline=15)
            dr.text((bx + 4, max(86, by - 17) + 1), f"Z{fi+1}", fill=15, font=f_sm)

    zy = 84 + row0_h + 22
    for fi, fr in enumerate(top_f):
        fy, fx = int(fr["y"]), int(fr["x"])
        for ci, (arr, mname) in enumerate(zip((p_arg, p_ours), ("argus-v3", "Prognos"))):
            x0 = xs[ci]
            dr.text((x0, zy), f"Z{fi+1} {mname} (1 cm @ y={fy}, x={fx}, Stichos {fr['score']:+.3f})", fill=15, font=f_sm)
            crop = arr[fy : fy + 1024, fx : fx + 1024]
            if crop.shape[:2] == (1024, 1024):
                dr.rectangle([x0 - 1, zy + 20, x0 + col_w + 1, zy + 20 + zoom_h + 2], fill=242, outline=120)
                im_z, _, zox, zoy = _fit_box_gray(crop, col_w, zoom_h)
                pg.paste(im_z, (x0 + zox, zy + 21 + zoy))
        zy += zoom_h + 36

    dst_fp.parent.mkdir(parents=True, exist_ok=True)
    pg.save(dst_fp, quality=82, optimize=True)


def export_segment_webps(npz_fp: Path, maps_dir: Path, stem: str, target_dim: int) -> tuple[int, int, float]:
    """Export compact grayscale WebP whole-segment maps for argus-v3 and Prognos."""
    maps_dir.mkdir(parents=True, exist_ok=True)
    npz_mtime = npz_fp.stat().st_mtime
    with np.load(npz_fp) as z:
        h, w = z["argus"].shape
        sc = min(1.0, target_dim / max(h, w))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        for key in ("argus", "ours"):
            dst = maps_dir / f"{stem}_{key}.webp"
            if dst.exists() and dst.stat().st_mtime >= npz_mtime:
                with Image.open(dst) as im_chk:
                    if im_chk.size == (nw, nh):
                        continue
            arr = z[key]
            if sc < 0.999:
                arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
            Image.fromarray(arr, mode="L").save(dst, format="WEBP", quality=78, method=4)
    return nw, nh, sc


def audit_storage(data_dir: Path, summaries: list[dict]) -> dict:
    totals = {
        "maps_u8_npz_bytes": 0,
        "jpg_maps_bytes": 0,
        "panels_bytes": 0,
        "json_bytes": 0,
        "total_downloaded_bytes": 0,
        "n_npz": 0,
        "raw_u8_3maps_bytes": 0,
        "raw_f16_3maps_bytes": 0,
        "raw_f16_ens_only_bytes": 0,
        "total_pixels": 0,
        "total_valid_cm2": 0.0,
    }
    seg_root = data_dir / "segments"
    if seg_root.exists():
        for fp in seg_root.rglob("*"):
            if not fp.is_file():
                continue
            sz = fp.stat().st_size
            totals["total_downloaded_bytes"] += sz
            if fp.name == "maps_u8.npz":
                totals["maps_u8_npz_bytes"] += sz
                totals["n_npz"] += 1
            elif fp.name in ("ours.jpg", "argus.jpg", "ensemble.jpg"):
                totals["jpg_maps_bytes"] += sz
            elif fp.name == "comparison_panel.jpg":
                totals["panels_bytes"] += sz
            elif fp.suffix == ".json":
                totals["json_bytes"] += sz

    for s in summaries:
        sh = s.get("source_meta", {}).get("shape_96um") or [16, 0, 0]
        px = int(sh[1]) * int(sh[2])
        totals["total_pixels"] += px
        totals["raw_u8_3maps_bytes"] += px * 4
        totals["raw_f16_3maps_bytes"] += px * 7
        totals["raw_f16_ens_only_bytes"] += px * 2
        totals["total_valid_cm2"] += float(s.get("source_meta", {}).get("area_cm2", 0.0))

    totals["total_valid_cm2"] = round(totals["total_valid_cm2"], 1)
    return totals


def build_explorer_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Stichos &mdash; Whole-Scroll Interactive Explorer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400;1,700&family=Atkinson+Hyperlegible+Mono:wght@400;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="../assets/style.css">
</head>
<body>
  <header class="site-header">
    <div class="wrapper-wide">
      <a class="site-title" href="../index.html">Stichos</a>
      <nav class="site-nav">
        <a href="../index.html">Reports</a>
        <a href="https://github.com/lucaswiman/stichos">GitHub</a>
      </nav>
    </div>
  </header>

  <main class="page-content" style="padding-top:1.25rem">
    <div class="wrapper-wide">
      <div class="explorer-tabs">
        <a class="tab-btn" href="../reports/2026-11-28-prognos-stichos/index.html" style="text-decoration:none">&larr; Prognos &amp; Stichos Report</a>
        <button class="tab-btn active" id="tabWhole" onclick="setTab('whole')">Whole-Scroll Explorer (<span id="nSegs">311</span> segments)</button>
        <button class="tab-btn" id="tabRegions" onclick="setTab('regions')">Stichos Text Regions (<span id="nRegs">...</span> 1 cm hits)</button>
        <span style="margin-left:auto;font-size:0.85rem;color:var(--muted)">Pinch / wheel zoom &middot; Drag pan &middot; Dbl-click zoom &middot; Keys: <code>1/2</code> Model &middot; <code>Q/E</code> Rotate &middot; <code>R</code> Fit &middot; <code>J/K</code> Next/Prev</span>
      </div>

      <!-- TAB 1: WHOLE-SCROLL INTERACTIVE EXPLORER -->
      <div id="panelWhole" class="explorer-layout">
        <aside class="explorer-sidebar">
          <div class="side-filters">
            <select id="sScroll" style="width:100%">
              <option value="ALL" selected>All 14 scrolls</option>
              <option value="UNREAD">Strictly zero labels (5 scrolls)</option>
            </select>
            <div style="display:flex;gap:0.4rem">
              <select id="sMinLS" style="flex:1">
                <option value="-9">All segments</option>
                <option value="0.05">LS &ge; +0.05</option>
                <option value="0.08" selected>Text detected (&ge; +0.08)</option>
                <option value="0.14">Strong text (&ge; +0.14)</option>
              </select>
              <select id="sSort" style="flex:1">
                <option value="zero_first" selected>Zero-label first</option>
                <option value="doc">Wrap / doc order</option>
                <option value="rank">Best text (all)</option>
                <option value="ls_max">Peak LS</option>
                <option value="area">Area cm&sup2;</option>
              </select>
            </div>
            <input id="sSearch" type="text" placeholder="Filter segment ID..." style="width:100%">
            <div id="pdfBar" class="pdf-bar"></div>
          </div>
          <div id="segList" class="seg-list"></div>
        </aside>

        <section class="explorer-stage">
          <div class="stage-toolbar">
            <div class="btn-group">
              <button class="tool-btn active" data-model="argus" onclick="setModel('argus')">argus-v3</button>
              <button class="tool-btn" data-model="ours" onclick="setModel('ours')">Prognos</button>
            </div>
            <select id="cmapSel" onchange="redraw()">
              <option value="bw" selected>Black Ink on White</option>
              <option value="gray">White Ink on Black</option>
              <option value="parchment">Ink on Parchment</option>
              <option value="inferno">Inferno</option>
            </select>
            <label class="gamma-ctl">Gamma <input id="gammaSl" type="range" min="0.45" max="1.8" step="0.05" value="1.0" oninput="redraw()"></label>
            <button class="tool-btn" onclick="rotateBy(90)" title="Rotate 90 degrees (E)">&#8635; 90&deg;</button>
            <button class="tool-btn" onclick="zoomBy(1.4)">+</button>
            <button class="tool-btn" onclick="zoomBy(1/1.4)">&minus;</button>
            <button class="tool-btn" onclick="resetView()">Reset</button>
            <button class="tool-btn" id="copyLinkBtn" onclick="copyShareLink()" title="Copy shareable link to this exact scroll &amp; region">Copy Link</button>
            <a id="curPdfLink" class="tool-btn" href="#" target="_blank" style="margin-left:auto;color:var(--accent)">Scroll PDF &darr;</a>
          </div>

          <div class="stage-meta" id="stageMeta">Select a segment on the left to explore.</div>

          <div class="canvas-wrap" id="canvasWrap">
            <canvas id="mainCanvas"></canvas>
          </div>
        </section>
      </div>

      <!-- TAB 2: DETECTED TEXT REGIONS TABLE / JUMP LIST -->
      <div id="panelRegions" style="display:none">
        <div class="viewer-controls">
          <label>Scroll:
            <select id="rScroll"><option value="ALL" selected>All 14 scrolls (zero-label first)</option><option value="UNREAD">Strictly zero labels (5 scrolls)</option></select>
          </label>
          <label>Min LS:
            <select id="rMinLS">
              <option value="0.05">&ge; +0.05</option>
              <option value="0.08" selected>&ge; +0.08 (clear strokes)</option>
              <option value="0.12">&ge; +0.12 (strong letters)</option>
              <option value="0.16">&ge; +0.16 (very strong)</option>
              <option value="0.20">&ge; +0.20 (top highlights)</option>
            </select>
          </label>
          <label>Search: <input id="rSearch" type="text" placeholder="e.g. 0172, 1667..." size="16"></label>
          <span class="viewer-stats" id="rStats"></span>
        </div>
        <div id="regGrid" class="reg-jump-grid"></div>
      </div>
    </div>
  </main>

  <footer class="site-footer">
    <div class="wrapper-wide">
      <p>Lower-resolution whole-scroll WebP maps (1280&nbsp;px for text-detected segments, 640&nbsp;px otherwise) rendered live with client-side colormaps. CT source: Vesuvius Challenge Open Data (CC BY-NC).</p>
    </div>
  </footer>

  <script>
    // Precompute Inferno 256-entry RGB LUT + Parchment LUT
    const INFERNO_STOPS = [
      [0,0,0,4],[32,27,12,65],[64,74,12,107],[96,120,28,109],[128,165,44,96],
      [160,207,68,70],[192,237,105,37],[224,251,155,6],[255,252,255,164]
    ];
    const LUT_INFERNO = new Uint8ClampedArray(256 * 3);
    const LUT_PARCH = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      let s0 = INFERNO_STOPS[0], s1 = INFERNO_STOPS[INFERNO_STOPS.length - 1];
      for (let k = 0; k < INFERNO_STOPS.length - 1; k++) {
        if (i >= INFERNO_STOPS[k][0] && i <= INFERNO_STOPS[k + 1][0]) { s0 = INFERNO_STOPS[k]; s1 = INFERNO_STOPS[k + 1]; break; }
      }
      const t = (i - s0[0]) / Math.max(1, s1[0] - s0[0]);
      LUT_INFERNO[i*3]   = Math.round(s0[1] + t * (s1[1] - s0[1]));
      LUT_INFERNO[i*3+1] = Math.round(s0[2] + t * (s1[2] - s0[2]));
      LUT_INFERNO[i*3+2] = Math.round(s0[3] + t * (s1[3] - s0[3]));
      // Dark carbon ink on warm papyrus parchment (#e8dcc2 -> #17120c)
      const u = i / 255;
      LUT_PARCH[i*3]   = Math.round(232 * (1 - u) + 23 * u);
      LUT_PARCH[i*3+1] = Math.round(220 * (1 - u) + 18 * u);
      LUT_PARCH[i*3+2] = Math.round(194 * (1 - u) + 12 * u);
    }

    let DATA = null;
    let CUR_SEG = null;
    let CUR_MODEL = "argus";
    let FILTERED_ROWS = [];
    const IMG_CACHE = new Map(); // url -> {gray: Uint8ClampedArray, w, h}
    let offCanvas = document.createElement("canvas");
    let offCtx = offCanvas.getContext("2d");
    let offKey = "";
    let curRec = null;
    let rafPending = false;

    // Camera state: (camX, camY) = image pixel at viewport center, scale = screen px / img px
    let scale = 1.0, camX = 0, camY = 0, rotDeg = 0;
    const MIN_SCALE = 0.08, MAX_SCALE = 24.0;
    const canvas = document.getElementById("mainCanvas");
    const ctx = canvas.getContext("2d");
    const wrap = document.getElementById("canvasWrap");

    function setTab(which) {
      document.getElementById("panelWhole").style.display = which === "whole" ? "grid" : "none";
      document.getElementById("panelRegions").style.display = which === "regions" ? "block" : "none";
      document.getElementById("tabWhole").classList.toggle("active", which === "whole");
      document.getElementById("tabRegions").classList.toggle("active", which === "regions");
      if (which === "whole") { resizeCanvas(); scheduleDraw(); }
    }

    function resizeCanvas() {
      const r = wrap.getBoundingClientRect();
      if (r.width > 10 && r.height > 10) {
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.round(r.width * dpr);
        canvas.height = Math.round(r.height * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    }
    window.addEventListener("resize", () => { resizeCanvas(); scheduleDraw(); });

    async function loadGray(url) {
      if (IMG_CACHE.has(url)) return IMG_CACHE.get(url);
      const img = new Image();
      img.decoding = "async";
      img.src = url;
      await img.decode();
      const tmp = document.createElement("canvas");
      tmp.width = img.naturalWidth;
      tmp.height = img.naturalHeight;
      const tctx = tmp.getContext("2d", { willReadFrequently: true });
      tctx.drawImage(img, 0, 0);
      const rgba = tctx.getImageData(0, 0, tmp.width, tmp.height).data;
      const gray = new Uint8ClampedArray(tmp.width * tmp.height);
      for (let i = 0; i < gray.length; i++) gray[i] = rgba[i * 4];
      const rec = { gray, w: tmp.width, h: tmp.height };
      if (IMG_CACHE.size > 36) IMG_CACHE.delete(IMG_CACHE.keys().next().value);
      IMG_CACHE.set(url, rec);
      return rec;
    }

    function ensureOffscreen(url, rec) {
      const cmap = document.getElementById("cmapSel").value;
      const gamma = document.getElementById("gammaSl").value;
      const key = `${url}|${cmap}|${gamma}`;
      if (key === offKey) return;
      offKey = key;
      const gVal = parseFloat(gamma);
      offCanvas.width = rec.w;
      offCanvas.height = rec.h;
      const id = offCtx.createImageData(rec.w, rec.h);
      const out = id.data;
      const g = rec.gray;
      const gLut = new Uint8ClampedArray(256);
      for (let i = 0; i < 256; i++) gLut[i] = Math.min(255, Math.max(0, Math.round(Math.pow(i / 255, gVal) * 255)));
      const lut = cmap === "inferno" ? LUT_INFERNO : (cmap === "parchment" ? LUT_PARCH : null);
      for (let i = 0; i < g.length; i++) {
        const v = gLut[g[i]];
        const p = i * 4;
        if (lut) {
          out[p] = lut[v * 3]; out[p+1] = lut[v * 3 + 1]; out[p+2] = lut[v * 3 + 2]; out[p+3] = 255;
        } else if (cmap === "bw") {
          const inv = 255 - v;
          out[p] = out[p+1] = out[p+2] = inv; out[p+3] = 255;
        } else {
          out[p] = out[p+1] = out[p+2] = v; out[p+3] = 255;
        }
      }
      offCtx.putImageData(id, 0, 0);
    }

    function screenToImg(sx, sy) {
      const r = wrap.getBoundingClientRect();
      const dx = sx - r.width / 2, dy = sy - r.height / 2;
      const rad = (-rotDeg * Math.PI) / 180;
      const c = Math.cos(rad), s = Math.sin(rad);
      return {
        x: camX + (dx * c - dy * s) / scale,
        y: camY + (dx * s + dy * c) / scale,
      };
    }

    function panByScreen(dsx, dsy) {
      const rad = (-rotDeg * Math.PI) / 180;
      const c = Math.cos(rad), s = Math.sin(rad);
      camX -= (dsx * c - dsy * s) / scale;
      camY -= (dsx * s + dsy * c) / scale;
      scheduleDraw();
    }

    function zoomAtScreen(sx, sy, factor) {
      const nextScale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale * factor));
      if (Math.abs(nextScale - scale) < 1e-6) return;
      const before = screenToImg(sx, sy);
      scale = nextScale;
      const after = screenToImg(sx, sy);
      camX += before.x - after.x;
      camY += before.y - after.y;
      scheduleDraw();
    }

    function drawFrame() {
      rafPending = false;
      if (!CUR_SEG || !curRec) return;
      const r = wrap.getBoundingClientRect();
      if (r.width < 10 || r.height < 10) return;
      const bgCol = document.getElementById("cmapSel").value === "bw" ? "#e9ecef" : "#08121b";
      ctx.fillStyle = bgCol;
      ctx.fillRect(0, 0, r.width, r.height);
      ctx.save();
      ctx.translate(r.width / 2, r.height / 2);
      if (rotDeg !== 0) ctx.rotate((rotDeg * Math.PI) / 180);
      ctx.scale(scale, scale);
      ctx.imageSmoothingEnabled = scale < 2.5;
      ctx.drawImage(offCanvas, -camX, -camY);
      ctx.restore();
    }

    function scheduleDraw() {
      if (!rafPending) {
        rafPending = true;
        requestAnimationFrame(drawFrame);
      }
    }

    function resetView() {
      if (!CUR_SEG) return;
      rotDeg = 0;
      const r = wrap.getBoundingClientRect();
      const w = CUR_SEG.webp_w, h = CUR_SEG.webp_h;
      scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, Math.min((r.width - 24) / w, (r.height - 24) / h)));
      camX = w / 2;
      camY = h / 2;
      scheduleDraw();
    }

    function rotateBy(delta) {
      rotDeg = (rotDeg + delta + 360) % 360;
      scheduleDraw();
    }

    function copyShareLink() {
      if (!CUR_SEG) return;
      const cxImg = Math.round(camX / CUR_SEG.webp_scale);
      const cyImg = Math.round(camY / CUR_SEG.webp_scale);
      const hash = `#seg=${encodeURIComponent(CUR_SEG.stem)}&m=${CUR_MODEL}&x=${Math.max(0, cxImg - 512)}&y=${Math.max(0, cyImg - 512)}&rot=${rotDeg}`;
      history.replaceState(null, "", hash);
      const url = window.location.href;
      navigator.clipboard?.writeText(url);
      const btn = document.getElementById("copyLinkBtn");
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = "Copy Link"; }, 1400);
    }

    function zoomToBox(fr) {
      if (!CUR_SEG) return;
      const r = wrap.getBoundingClientRect();
      const bx = fr.x * CUR_SEG.webp_scale;
      const by = fr.y * CUR_SEG.webp_scale;
      const bsz = 1024 * CUR_SEG.webp_scale;
      scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, Math.min(r.width / (bsz * 1.45), r.height / (bsz * 1.45))));
      camX = bx + bsz / 2;
      camY = by + bsz / 2;
      scheduleDraw();
    }

    function zoomBy(factor) {
      const r = wrap.getBoundingClientRect();
      zoomAtScreen(r.width / 2, r.height / 2, factor);
    }

    async function redraw() {
      if (!CUR_SEG) return;
      const segStem = CUR_SEG.stem;
      const model = CUR_MODEL;
      const url = `./maps/${segStem}_${model}.webp`;
      const rec = await loadGray(url);
      if (!CUR_SEG || CUR_SEG.stem !== segStem || CUR_MODEL !== model) return;
      curRec = rec;
      ensureOffscreen(url, rec);
      scheduleDraw();
    }

    async function selectSeg(seg, jumpFrame = null) {
      CUR_SEG = seg;
      document.querySelectorAll(".seg-item").forEach(el => el.classList.toggle("active", el.dataset.stem === seg.stem));
      const cropNote = seg.is_cropped ? ` &middot; <span style="color:var(--accent)">center-cropped ${seg.dec_w}&times;${seg.dec_h} of ${seg.full_w}&times;${seg.full_h} px</span>` : "";
      document.getElementById("stageMeta").innerHTML =
        `<strong>${seg.scroll} ${seg.wrap_label ? seg.wrap_label + " " : ""}(${seg.gid})</strong> <span style="color:var(--muted)">[${seg.prov_label}]</span> &middot; ${seg.area_cm2.toFixed(1)} cm&sup2;${cropNote} ` +
        `&middot; z0=${seg.best_z0} (${seg.offset_um >= 0 ? "+" : ""}${seg.offset_um}&nbsp;&mu;m, ${seg.best_order}) ` +
        `&middot; Peak Stichos: <strong>argus-v3 <code>${seg.argus_max >= 0 ? "+" : ""}${seg.argus_max.toFixed(3)}</code></strong> ` +
        `| Prognos <code>${seg.ours_max >= 0 ? "+" : ""}${seg.ours_max.toFixed(3)}</code>`;
      const pdfL = document.getElementById("curPdfLink");
      pdfL.href = `../pdfs/${seg.scroll}.pdf`;
      pdfL.textContent = `${seg.scroll}.pdf (${DATA.pdfs[seg.scroll] || ""}) ↓`;

      resizeCanvas();
      if (jumpFrame) zoomToBox(jumpFrame);
      else resetView();
      await redraw();
      // Preload other model silently for instant switching
      for (const m of ["argus", "ours"]) {
        if (m !== CUR_MODEL) loadGray(`./maps/${seg.stem}_${m}.webp`);
      }
    }

    function setModel(m) {
      if (m !== "argus" && m !== "ours") m = "argus";
      CUR_MODEL = m;
      document.querySelectorAll("[data-model]").forEach(b => b.classList.toggle("active", b.dataset.model === m));
      redraw();
    }

    // Trackpad pinch (ctrlKey+wheel), 2-finger trackpad pan (deltaX != 0), & smooth mouse wheel zoom
    wrap.addEventListener("wheel", e => {
      e.preventDefault();
      const r = wrap.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      if (e.ctrlKey) {
        // Browser trackpad pinch-to-zoom
        const dy = Math.max(-80, Math.min(80, e.deltaY));
        zoomAtScreen(mx, my, Math.exp(-dy * 0.012));
      } else if (e.deltaMode === 0 && Math.abs(e.deltaX) > 0) {
        // Two-finger trackpad 2D pan
        panByScreen(-e.deltaX, -e.deltaY);
      } else {
        // Mouse wheel or vertical scroll -> smooth proportional zoom anchored at cursor
        const dy = e.deltaMode === 1 ? e.deltaY * 28 : e.deltaY;
        const clamped = Math.max(-160, Math.min(160, dy));
        zoomAtScreen(mx, my, Math.exp(-clamped * 0.0022));
      }
    }, { passive: false });

    // Safari native trackpad gesture pinch support
    let gestureLastScale = 1.0;
    wrap.addEventListener("gesturestart", e => { e.preventDefault(); gestureLastScale = 1.0; }, { passive: false });
    wrap.addEventListener("gesturechange", e => {
      e.preventDefault();
      const r = wrap.getBoundingClientRect();
      const mx = (e.clientX ? e.clientX - r.left : r.width / 2);
      const my = (e.clientY ? e.clientY - r.top : r.height / 2);
      const factor = e.scale / Math.max(gestureLastScale, 1e-4);
      gestureLastScale = e.scale;
      zoomAtScreen(mx, my, factor);
    }, { passive: false });

    // Unified Pointer Events: mouse drag, 1-finger touch pan, and 2-finger touch pinch-to-zoom + pan
    const activePtrs = new Map();
    let pinchPrevDist = 0, pinchPrevMid = null;
    wrap.addEventListener("pointerdown", e => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      wrap.setPointerCapture(e.pointerId);
      activePtrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      wrap.classList.add("dragging");
      if (activePtrs.size === 2) {
        const [a, b] = [...activePtrs.values()];
        pinchPrevDist = Math.hypot(b.x - a.x, b.y - a.y);
        pinchPrevMid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
      }
    });
    wrap.addEventListener("pointermove", e => {
      if (!activePtrs.has(e.pointerId)) return;
      const prev = activePtrs.get(e.pointerId);
      const cur = { x: e.clientX, y: e.clientY };
      activePtrs.set(e.pointerId, cur);
      if (activePtrs.size === 1) {
        panByScreen(cur.x - prev.x, cur.y - prev.y);
      } else if (activePtrs.size >= 2) {
        const [a, b] = [...activePtrs.values()];
        const dist = Math.hypot(b.x - a.x, b.y - a.y);
        const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
        if (pinchPrevMid) {
          panByScreen(mid.x - pinchPrevMid.x, mid.y - pinchPrevMid.y);
        }
        if (pinchPrevDist > 4 && dist > 4) {
          const r = wrap.getBoundingClientRect();
          zoomAtScreen(mid.x - r.left, mid.y - r.top, dist / pinchPrevDist);
        }
        pinchPrevDist = dist;
        pinchPrevMid = mid;
      }
    });
    function endPtr(e) {
      activePtrs.delete(e.pointerId);
      if (activePtrs.size < 2) { pinchPrevDist = 0; pinchPrevMid = null; }
      if (activePtrs.size === 0) wrap.classList.remove("dragging");
    }
    wrap.addEventListener("pointerup", endPtr);
    wrap.addEventListener("pointercancel", endPtr);

    // Double-click / Shift+double-click zoom at cursor
    wrap.addEventListener("dblclick", e => {
      const r = wrap.getBoundingClientRect();
      zoomAtScreen(e.clientX - r.left, e.clientY - r.top, e.shiftKey ? 0.5 : 2.0);
    });

    function stepSeg(delta) {
      if (!FILTERED_ROWS.length || !CUR_SEG) return;
      const idx = FILTERED_ROWS.findIndex(s => s.stem === CUR_SEG.stem);
      const next = Math.max(0, Math.min(FILTERED_ROWS.length - 1, (idx < 0 ? 0 : idx) + delta));
      if (next !== idx) {
        selectSeg(FILTERED_ROWS[next]);
        const el = document.querySelector(`.seg-item[data-stem="${FILTERED_ROWS[next].stem}"]`);
        el?.scrollIntoView({ block: "nearest" });
      }
    }

    document.addEventListener("keydown", e => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key === "1") setModel("argus");
      else if (e.key === "2") setModel("ours");
      else if (e.key === "q" || e.key === "Q") rotateBy(-90);
      else if (e.key === "e" || e.key === "E") rotateBy(90);
      else if (e.key === "r" || e.key === "R" || e.key === "0") resetView();
      else if (e.key === "+" || e.key === "=") zoomBy(1.35);
      else if (e.key === "-" || e.key === "_") zoomBy(1 / 1.35);
      else if (e.key === "j" || e.key === "J" || e.key === "]") stepSeg(1);
      else if (e.key === "k" || e.key === "K" || e.key === "[") stepSeg(-1);
      else if (e.key === "ArrowLeft") { e.preventDefault(); panByScreen(80, 0); }
      else if (e.key === "ArrowRight") { e.preventDefault(); panByScreen(-80, 0); }
      else if (e.key === "ArrowUp") { e.preventDefault(); panByScreen(0, 80); }
      else if (e.key === "ArrowDown") { e.preventDefault(); panByScreen(0, -80); }
    });

    function renderSegList() {
      const sc = document.getElementById("sScroll").value;
      const minLS = parseFloat(document.getElementById("sMinLS").value);
      const sortBy = document.getElementById("sSort").value;
      const q = document.getElementById("sSearch").value.trim().toLowerCase();

      const pdfBar = document.getElementById("pdfBar");
      if (sc !== "ALL" && sc !== "UNREAD" && DATA.pdfs[sc]) {
        pdfBar.innerHTML = `<a href="../pdfs/${sc}.pdf" target="_blank">Download ${sc}.pdf (${DATA.pdfs[sc]}) &darr;</a>`;
        pdfBar.style.display = "block";
      } else {
        pdfBar.style.display = "none";
      }

      let rows = DATA.segments.filter(s => {
        if (sc === "UNREAD" && !s.is_unread_scroll) return false;
        if (sc !== "ALL" && sc !== "UNREAD" && s.scroll !== sc) return false;
        if (s.argus_max < minLS) return false;
        if (q && !(s.scroll + "/" + s.gid).toLowerCase().includes(q)) return false;
        return true;
      });
      rows.sort((a, b) => {
        if (sortBy === "zero_first") {
          return (a.prov_rank - b.prov_rank) || (b.argus_max - a.argus_max);
        }
        if (sortBy === "ls_max") return b.argus_max - a.argus_max;
        if (sortBy === "area") return b.area_cm2 - a.area_cm2;
        if (sortBy === "doc") return (a.prov_rank - b.prov_rank) || a.scroll.localeCompare(b.scroll) || (a.doc_rank - b.doc_rank);
        return (b.argus_mean + 0.5 * b.argus_max) - (a.argus_mean + 0.5 * a.argus_max);
      });
      FILTERED_ROWS = rows;

      const listEl = document.getElementById("segList");
      if (!rows.length) {
        listEl.innerHTML = `<div style="padding:1rem;color:var(--muted);font-size:0.86rem">No segments match this Stichos filter. Try lowering the threshold above to &ldquo;All segments&rdquo;.</div>`;
        return;
      }
      listEl.innerHTML = rows.map(s => `
        <div class="seg-item ${CUR_SEG && CUR_SEG.stem === s.stem ? "active" : ""}" data-stem="${s.stem}" onclick='pickByStem(${JSON.stringify(s.stem)})'>
          <div class="seg-item-top">
            <span class="seg-id">${s.scroll} ${s.wrap_label ? s.wrap_label : s.gid.slice(-8)}</span>
            <span class="seg-ls ${s.argus_max >= 0.14 ? "hi" : ""}">${s.argus_max >= 0 ? "+" : ""}${s.argus_max.toFixed(2)}</span>
          </div>
          <div class="seg-item-sub">${s.prov_label} &middot; ${s.area_cm2.toFixed(1)} cm&sup2; &middot; ${s.best_order}</div>
        </div>`).join("");
      if (!CUR_SEG || !rows.some(s => s.stem === CUR_SEG.stem)) selectSeg(rows[0]);
    }

    function pickByStem(stem, jumpFrame = null) {
      const seg = DATA.segments.find(s => s.stem === stem);
      if (seg) {
        setTab("whole");
        selectSeg(seg, jumpFrame);
      }
    }

    function renderRegions() {
      const sc = document.getElementById("rScroll").value;
      const minLS = parseFloat(document.getElementById("rMinLS").value);
      const q = document.getElementById("rSearch").value.trim().toLowerCase();
      let regs = DATA.regions.filter(r => {
        if (sc === "UNREAD" && !r.is_unread_scroll) return false;
        if (sc !== "ALL" && sc !== "UNREAD" && r.scroll !== sc) return false;
        if (r.score < minLS) return false;
        if (q && !(r.scroll + "/" + r.gid).toLowerCase().includes(q)) return false;
        return true;
      });
      regs.sort((a, b) => (a.prov_rank - b.prov_rank) || (b.score - a.score));
      document.getElementById("rStats").textContent = `${regs.length} flagged 1 cm text regions`;
      document.getElementById("regGrid").innerHTML = regs.slice(0, 300).map(r => `
        <div class="reg-jump-card" onclick='pickByStem(${JSON.stringify(r.stem)}, ${JSON.stringify({x: r.x, y: r.y, score: r.score})})'>
          <div class="seg-item-top">
            <span class="region-title">${r.scroll} / ${r.gid} <span style="color:var(--muted);font-weight:400;font-size:0.8em">[${r.prov_label}]</span></span>
            <span class="region-badge">LS ${r.score >= 0 ? "+" : ""}${r.score.toFixed(3)}</span>
          </div>
          <div class="seg-item-sub" style="margin-top:0.35rem">
            1 cm @ (y=${r.y}, x=${r.x}) &middot; z0=${r.best_z0} (${r.offset_um >= 0 ? "+" : ""}${r.offset_um} &mu;m, ${r.best_order}) &middot; Click to open zoomed in explorer &rarr;
          </div>
        </div>`).join("");
    }

    fetch("./data.json").then(r => r.json()).then(d => {
      DATA = d;
      document.getElementById("nSegs").textContent = d.segments.length;
      document.getElementById("nRegs").textContent = d.regions.length;
      const scCounts = {};
      const scProv = {};
      for (const s of d.segments) {
        scCounts[s.scroll] = (scCounts[s.scroll] || 0) + 1;
        scProv[s.scroll] = [s.prov_rank, s.prov_label];
      }
      const scOrder = Object.keys(scCounts).sort((a, b) => (scProv[a][0] - scProv[b][0]) || a.localeCompare(b));
      for (const sc of scOrder) {
        for (const selId of ["sScroll", "rScroll"]) {
          const opt = document.createElement("option");
          opt.value = sc;
          opt.textContent = `${sc} — ${scProv[sc][1]} (${scCounts[sc]} segs)`;
          document.getElementById(selId).appendChild(opt);
        }
      }
      renderSegList();
      renderRegions();
      // Support deep-link URLs like #seg=PHerc0172_20251210153304&m=ours&x=3584&y=4608&rot=0
      if (window.location.hash.length > 1) {
        const hp = new URLSearchParams(window.location.hash.slice(1));
        const st = hp.get("seg");
        if (st) {
          const seg = DATA.segments.find(s => s.stem === st);
          if (seg) {
            if (hp.get("m")) setModel(hp.get("m"));
            if (hp.get("rot")) rotDeg = parseInt(hp.get("rot"), 10) || 0;
            const hx = hp.get("x"), hy = hp.get("y");
            selectSeg(seg, (hx !== null && hy !== null) ? { x: parseInt(hx, 10) || 0, y: parseInt(hy, 10) || 0 } : null);
          }
        }
      }
    });

    for (const id of ["sScroll", "sMinLS", "sSort"]) document.getElementById(id).addEventListener("change", renderSegList);
    document.getElementById("sSearch").addEventListener("input", renderSegList);
    for (const id of ["rScroll", "rMinLS"]) document.getElementById(id).addEventListener("change", renderRegions);
    document.getElementById("rSearch").addEventListener("input", renderRegions);
  </script>
</body>
</html>
"""


def build_landing_html(
    n_segs: int,
    n_scrolls: int,
    tot_cm2: float,
    n_flagged_regions: int,
    pdf_sizes: dict[str, int],
) -> str:
    def _pill(sc: str, sz: int, highlight: bool = False) -> str:
        cls = "btn btn-accent" if highlight else "btn"
        meta_col = "#0d1f2d" if highlight else "var(--muted)"
        return (
            f'          <a class="{cls}" style="font-size:0.84rem;padding:0.35rem 0.65rem" '
            f'href="./pdfs/{html.escape(sc)}.pdf" target="_blank">{html.escape(sc)}.pdf '
            f'<span style="color:{meta_col};font-weight:400">({fmt_bytes(sz)})</span></a>'
        )
    zero_label_pills = "\n".join(
        _pill(sc, sz, highlight=True) for sc, sz in sorted(pdf_sizes.items()) if sc in STRICT_ZERO_LABEL_SCROLLS
    )
    other_pdf_pills = "\n".join(
        _pill(sc, sz, highlight=False) for sc, sz in sorted(pdf_sizes.items()) if sc not in STRICT_ZERO_LABEL_SCROLLS
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Stichos &mdash; Herculaneum Scroll Ink Research</title>
  <meta name="description" content="Stichos: research reports, interactive whole-scroll ink explorer, and wrap-ordered folios for the Vesuvius Challenge.">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400;1,700&family=Atkinson+Hyperlegible+Mono:wght@400;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="./assets/style.css">
</head>
<body>
  <header class="site-header">
    <div class="wrapper">
      <a class="site-title" href="./index.html">Stichos</a>
      <nav class="site-nav">
        <a href="./index.html" class="active">Reports</a>
        <a href="https://github.com/lucaswiman/stichos">GitHub</a>
      </nav>
    </div>
  </header>

  <main class="page-content">
    <div class="wrapper">
      <div class="home">
        <p style="color:var(--muted);margin-bottom:1.75rem">
          Herculaneum papyrus ink detection, Greek letter-arrangement depth ranging (<code>Stichos</code>), and
          transductive multi-scroll pretraining (<code>Prognos</code>).
        </p>

        <h2 class="post-list-heading" style="margin-top:0">Research Reports</h2>
        <ul class="post-list">
          <li>
            <span class="post-meta">Nov 28, 2026 &middot; Progress Report &middot; Author: Gemini 4 Neon (directed by Lucas Wiman)</span>
            <h3><a href="./reports/2026-11-28-prognos-stichos/index.html">Prognos &amp; Stichos: Pretrained Ink Detection and OCR-Guided Depth Ranging Across All {n_scrolls} Public Herculaneum Scrolls</a></h3>
            <p style="color:var(--muted);margin:0.45rem 0 0.75rem;font-size:0.95rem">
              Training <code>Stichos</code> (Greek stroke/letter-center detector) and <code>Prognos</code> (16-scroll
              transductively pretrained ink model), using <code>Stichos</code> for label-free Z-depth focusing, and
              decoding all {n_segs} public S3 segments ({tot_cm2:,.0f}&nbsp;cm&sup2;) alongside <code>argus-v3</code>.
            </p>
            <div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;margin-bottom:0.65rem">
              <a class="btn btn-accent" style="font-size:0.86rem;padding:0.35rem 0.75rem" href="./reports/2026-11-28-prognos-stichos/index.html">Read Report &rarr;</a>
              <a class="btn" style="font-size:0.86rem;padding:0.35rem 0.75rem" href="./viewer/index.html">Interactive Explorer ({n_segs} segments)</a>
              <a class="btn" style="font-size:0.86rem;padding:0.35rem 0.75rem" href="https://huggingface.co/lucaswiman/prognos-v1" target="_blank">Prognos v1 (HF)</a>
              <a class="btn" style="font-size:0.86rem;padding:0.35rem 0.75rem" href="https://huggingface.co/lucaswiman/stichos-v1" target="_blank">Stichos v1 (HF)</a>
            </div>
            <p style="margin:0 0 0.6rem;font-size:0.9rem;color:var(--muted)">
              Top strictly zero-label scrolls (100% uncropped):
              <a href="./viewer/index.html#seg=PHerc1667_20240304144031&amp;m=argus">PHerc1667 / w018</a> &middot;
              <a href="./viewer/index.html#seg=PHerc1667_20251223230000&amp;m=argus">PHerc1667 / w031</a> &middot;
              <a href="./viewer/index.html#seg=PHerc0343_20261007213123&amp;m=argus">PHerc0343 / w047</a> &middot;
              <a href="./viewer/index.html#seg=PHerc0306B_20261028110559&amp;m=argus">PHerc0306B / w074</a> &middot;
              <a href="./viewer/index.html#seg=PHerc0211_20261028201525&amp;m=argus">PHerc0211</a>
            </p>
            <details style="margin-top:0.45rem">
              <summary style="cursor:pointer;font-size:0.9rem;color:var(--link)">Wrap-ordered black-and-white scroll PDFs (14 scrolls)</summary>
              <p style="font-size:0.8rem;color:var(--muted);margin:0.65rem 0 0.4rem;font-weight:700;text-transform:uppercase;letter-spacing:0.04em">
                Strictly zero labels in Prognos training (5 scrolls)
              </p>
              <div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.75rem">
{zero_label_pills}
              </div>
              <p style="font-size:0.8rem;color:var(--muted);margin:0 0 0.4rem;font-weight:700;text-transform:uppercase;letter-spacing:0.04em">
                Pseudo-labeled, human-labeled, &amp; Scroll 1 (9 scrolls)
              </p>
              <div style="display:flex;flex-wrap:wrap;gap:0.45rem">
{other_pdf_pills}
              </div>
            </details>
          </li>
        </ul>
      </div>
    </div>
  </main>

  <footer class="site-footer">
    <div class="wrapper">
      <ul class="social-media-list">
        <li><a href="https://github.com/lucaswiman/stichos">GitHub (stichos)</a></li>
        <li><a href="https://lucaswiman.github.io/">lucaswiman.github.io</a></li>
      </ul>
      <p>&copy; 2026 Lucas Wiman &middot; CT source data: Vesuvius Challenge Open Data (CC BY-NC).</p>
    </div>
  </footer>
</body>
</html>
"""


def build_blog_html(
    summaries: list[dict],
    errors: list[dict],
    storage: dict,
    pdf_sizes: dict[str, int],
    explorer_bytes: int,
    featured_excerpts: list[dict],
    n_flagged_regions: int,
    n_flagged_unread_regions: int,
) -> str:
    by_sc: dict[str, list[dict]] = {}
    for s in summaries:
        by_sc.setdefault(s["scroll"], []).append(s)

    scroll_rows = []
    for sc in sorted(by_sc.keys()):
        xs = by_sc[sc]
        area = sum(float(x.get("source_meta", {}).get("area_cm2", 0.0)) for x in xs)
        valid_xs = [x for x in xs if x["metrics"]["argus"]["n_frames"] > 0]
        def _stats(key):
            ms = [x["metrics"][key]["ls_mean"] for x in valid_xs]
            mxs = [x["metrics"][key]["ls_max"] for x in valid_xs]
            return (f"{np.mean(ms):+.3f} ({np.max(mxs):+.3f})" if ms else "n/a")
        n_pos = sum(1 for x in valid_xs if x["metrics"]["argus"]["ls_max"] >= 0.08)
        if sc in HUMAN_LABELED_SCROLLS:
            kind = "human-labeled"
        elif sc in PSEUDO_ONLY_SCROLLS:
            kind = "pseudo-labels only"
        elif sc == "PHercParis4":
            kind = "Scroll 1 (no pack labels)"
        else:
            kind = "zero labels"
        pdf_sz = fmt_bytes(pdf_sizes.get(sc, 0))
        scroll_rows.append(
            f"<tr><td><code>{html.escape(sc)}</code> <span style='color:var(--muted);font-size:0.8em'>({kind})</span></td>"
            f"<td class='num'>{len(xs)}</td>"
            f"<td class='num'>{area:.1f}</td>"
            f"<td class='num'>{n_pos}</td>"
            f"<td class='num'><strong>{_stats('argus')}</strong></td>"
            f"<td class='num'>{_stats('ours')}</td>"
            f"<td><a href='../../pdfs/{html.escape(sc)}.pdf' target='_blank'>{html.escape(sc)}.pdf</a> <span style='color:var(--muted);font-size:0.8em'>({pdf_sz})</span></td></tr>"
        )
    scroll_table_html = "\n".join(scroll_rows)

    excerpt_blocks = []
    for ex in featured_excerpts:
        excerpt_blocks.append(
            f"""<h3>{html.escape(ex['scroll'])} / <code>{html.escape(ex['gid'])}</code> &mdash; {html.escape(ex['headline'])}</h3>
<p>{html.escape(ex['blurb'])} (<a href="../../viewer/index.html#seg={html.escape(ex['stem'])}&amp;m=argus">Open in explorer</a> &middot; <a href="../../pdfs/{html.escape(ex['scroll'])}.pdf" target="_blank">{html.escape(ex['scroll'])}.pdf</a>)</p>
<figure class="wide-fig">
  <img loading="lazy" src="{html.escape(ex['img_rel'])}" alt="{html.escape(ex['scroll'])} {html.escape(ex['gid'])} comparison panel">
  <figcaption>{html.escape(ex['caption'])}</figcaption>
</figure>"""
        )
    excerpts_html = "\n\n".join(excerpt_blocks)

    n_segs = len(summaries)
    n_scrolls = len(by_sc)
    tot_cm2 = storage["total_valid_cm2"]
    tot_pdf_bytes = sum(pdf_sizes.values())
    n_cropped = 0
    for s in summaries:
        sm = s.get("source_meta", {})
        if sm.get("uncropped_local"):
            continue
        sh96 = sm.get("shape_96um", [0, 0, 0])
        rsh = sm.get("raw_shape", sh96)
        pitch = float(sm.get("pitch_um", 9.6))
        if (sh96[1] == 6144 and int(round(rsh[1] * pitch / 9.6)) > 6144) or (
            sh96[2] == 6144 and int(round(rsh[2] * pitch / 9.6)) > 6144
        ):
            n_cropped += 1

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prognos &amp; Stichos &mdash; Research Report</title>
  <meta name="author" content="Gemini 4 Neon">
  <meta name="description" content="End-to-end 3D CT ink decoding across all 311 public Vesuvius Challenge surface volumes using transductive 3D-to-2D pretraining (Prognos), Stichos stroke-arrangement depth ranging, and published argus-v3.">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400;1,700&family=Atkinson+Hyperlegible+Mono:wght@400;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.28/dist/katex.min.css" crossorigin="anonymous">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.28/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.28/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
  <script>
    document.addEventListener("DOMContentLoaded", function() {{
      if (window.renderMathInElement) {{
        renderMathInElement(document.body, {{
          delimiters: [
            {{left: "$$", right: "$$", display: true}},
            {{left: "\\\\(", right: "\\\\)", display: false}}
          ]
        }});
      }}
    }});
  </script>
  <link rel="stylesheet" href="../../assets/style.css">
</head>
<body>
  <header class="site-header">
    <div class="wrapper">
      <a class="site-title" href="../../index.html">Stichos</a>
      <nav class="site-nav">
        <a href="../../index.html">Reports</a>
        <a href="https://github.com/lucaswiman/stichos">GitHub</a>
      </nav>
    </div>
  </header>

  <main class="page-content">
    <div class="wrapper">
      <article class="post h-entry">
        <header class="post-header">
          <h1 class="post-title">Prognos &amp; Stichos: Pretrained Ink Detection and OCR-Guided Depth Ranging Across All 14 Public Herculaneum Scrolls</h1>
          <p class="post-subtitle">A transductively pretrained ink model, a synthetic-on-noise Greek letter detector for label-free Z-depth focusing, and a full AWS sweep across {n_segs} surface volumes ({tot_cm2:,.0f}&nbsp;cm&sup2;).</p>
          <p class="post-meta">November 28, 2026 &middot; Progress Report &middot; Author: <strong>Gemini 4 Neon</strong> (directed by Lucas Wiman)</p>
          <div class="explorer-tabs" style="margin-top:1rem;margin-bottom:0">
            <a class="tab-btn active" href="./index.html" style="text-decoration:none">Progress Report</a>
            <a class="tab-btn" href="../../viewer/index.html" style="text-decoration:none">Interactive Explorer ({n_segs} segments) &rarr;</a>
            <a class="tab-btn" href="#scroll-pdfs" style="text-decoration:none">Per-Scroll PDFs &darr;</a>
            <a class="tab-btn" href="https://huggingface.co/lucaswiman/prognos-v1" target="_blank" style="text-decoration:none">Prognos v1 (HF)</a>
            <a class="tab-btn" href="https://huggingface.co/lucaswiman/stichos-v1" target="_blank" style="text-decoration:none">Stichos v1 (HF)</a>
          </div>
        </header>

        <div class="post-content">
          <p>
            The <a href="https://scrollprize.org/">Vesuvius Challenge</a> now hosts <strong>14 Herculaneum scrolls
            ({n_segs} unrolled surface volumes)</strong> on public S3, scanned across different synchrotrons, energies,
            and voxel pitches (<code>2.4&ndash;9.6&nbsp;&mu;m</code>). Yet turning those public volumes into readable Greek
            still hits two practical walls:
          </p>
          <ol>
            <li><strong>Focus &amp; orientation:</strong> an unrolled surface mesh often sits tens of microns above or below the physical ink layer&mdash;or has its surface normal inverted&mdash;so running an ink detector at the default center slice can miss real writing completely.</li>
            <li><strong>Cross-scroll generalization:</strong> supervised ink models trained on a handful of labeled scrolls often degrade when moved to an unseen scroll with different papyrus texture or scan contrast.</li>
          </ol>
          <p>
            This progress report tests a concrete idea for each wall&mdash;<a href="https://huggingface.co/lucaswiman/stichos-v1"><strong>Stichos v1</strong></a>
            (using a synthetic-data Greek letter detector as a label-free autofocus) and
            <a href="https://huggingface.co/lucaswiman/prognos-v1"><strong>Prognos v1</strong></a> (self-supervised
            pretraining across unlabeled 3D CT from all 16 scrolls)&mdash;and applies the resulting pipeline across every
            public surface volume on S3.
          </p>

          <div class="Toast">
            <strong>TL;DR</strong>
            <ol style="margin:0.35rem 0 0.2rem;padding-left:1.35rem">
              <li><strong>A new pretrained ink model (<a href="https://huggingface.co/lucaswiman/prognos-v1"><code>Prognos v1</code></a>):</strong> transductively pretrained on unlabeled 3D CT across 16 scrolls and fine-tuned at 384&nbsp;px. Pretraining gives a solid <code>+0.059</code> Macro AP gain over a matched from-scratch baseline and slightly edges out <code>argus-v3</code> on faint-ink <code>PHerc1447 w060</code> AP/AUC, <em>but it is still not SOTA</em>&mdash;visually, published <code>argus-v3</code> remains noticeably cleaner and more legible on essentially every decoded scroll.</li>
              <li><strong>A Greek stroke &amp; letter OCR detector (<a href="https://huggingface.co/lucaswiman/stichos-v1"><code>Stichos v1</code></a>):</strong> trained purely on degraded <a href="https://doi.org/10.5281/zenodo.13825618">HomerComp</a> papyrus layouts planted onto real scroll noise (zero fine-tuning on target scrolls) to localize strokes, Greek character classes, and letter centers.</li>
              <li><strong>Label-free depth autofocus with <code>Stichos</code>:</strong> measuring how much <code>Stichos</code> letter-center activations collapse under 128&nbsp;px tile shuffling automatically selects the optimal Z-depth plane and Z-normal polarity (<code>up</code> vs. <code>down</code>) on unrolled scrolls&mdash;no ink labels needed.</li>
              <li><strong>Full sweep across all {n_segs} public segments (14 scrolls):</strong> browse the <a href="../../viewer/index.html">Interactive Explorer</a> (defaulting to <code>argus-v3</code> at our <code>Stichos</code>-focused depth, with <code>Prognos</code> one keystroke away) or download clean full-page black-and-white <code>argus-v3</code> PDFs below. Focusing on the 5 scrolls that had <em>zero labels of any kind</em> in <code>Prognos</code> training (all decoded 100% uncropped), three of the clearest segments to jump straight into:
                <a href="../../viewer/index.html#seg=PHerc1667_20240304144031&amp;m=argus"><strong>PHerc1667 / w018</strong></a> (five consecutive columns across a 209&nbsp;cm&sup2; uncropped wrap; see also <a href="../../viewer/index.html#seg=PHerc1667_20251223230000&amp;m=argus"><strong>w031</strong></a>),
                <a href="../../viewer/index.html#seg=PHerc0343_20261007213123&amp;m=argus"><strong>PHerc0343 / w047</strong></a> (sharp full-width line across the strip), and
                <a href="../../viewer/index.html#seg=PHerc0306B_20261028110559&amp;m=argus"><strong>PHerc0306B / w074</strong></a> (clear horizontal line across center; see also <a href="../../viewer/index.html#seg=PHerc0211_20261028201525&amp;m=argus"><strong>PHerc0211</strong></a>).
              </li>
            </ol>
          </div>

          <p>
            <strong>Why the names?</strong> We call the ink model <strong>Prognos</strong> (Ancient Greek
            <em>&pi;&rho;&#972;&gamma;&nu;&omega;&sigma;&iota;&sigmaf;</em> /
            <em>&pi;&rho;&omicron;&gamma;&iota;&gamma;&nu;&#974;&sigma;&kappa;&omega;</em>, &ldquo;known beforehand / already
            seen&rdquo;), reflecting its transductive pretraining on unlabeled CT from the target scrolls before seeing ink labels.
            We call the letter detector <strong>Stichos</strong> (<em>&sigma;&tau;&#943;&chi;&omicron;&sigmaf;</em>, &ldquo;a line
            of verse / row of writing&rdquo;&mdash;the papyrological unit for a line in a scroll column), reflecting its job of
            recognizing when ink forms coherent lines of Greek letters rather than papyrus fiber noise.
          </p>

          <div class="cta-banner">
            <div>
              <strong>Companion Interactive Explorer + Clean Full-Page Scroll PDFs</strong><br>
              <span style="color:var(--muted);font-size:0.9rem">Pinch/wheel zoom, pan, and rotate across all {n_segs} decoded segments (flipping live between <code>argus-v3</code> and <code>Prognos</code> in Black Ink on White, Parchment, or Inferno), jump to any of {n_flagged_regions} <code>Stichos</code>-flagged 1&nbsp;cm regions, or download clean wrap-ordered black-and-white <code>argus-v3</code> scroll PDFs below.</span>
            </div>
            <a class="btn btn-accent" href="../../viewer/index.html">Open Interactive Explorer &rarr;</a>
          </div>

          <h2>1. Stichos: Using Greek Letter Geometry as a Label-Free Autofocus</h2>
          <p>
            When you decode a newly unrolled segment, maximizing raw ink density across candidate Z-depths fails badly:
            bright cracks, mineral streaks, and delaminated adjacent wraps often trigger higher mean probability than faint
            carbon ink. What actually separates true writing from papyrus artifacts is <strong>spatial arrangement</strong>:
            ancient ink forms evenly spaced Greek letters along horizontal lines, whereas fiber texture looks much the same
            no matter how you scramble small patches of it.
          </p>
          <p>
            To capture that signal without ever touching target-scroll ink labels, we trained <strong>Stichos</strong>
            (<code>code/letters_truth/letterseg.py</code>)&mdash;a lightweight ResNet-18 U-Net taking a 1&nbsp;cm ink patch
            (<code>1024&times;1024&nbsp;px</code> pooled to <code>192&times;192</code>) and predicting three outputs jointly:
            a clean stroke mask, a 25-class Greek character map (24 letters + background), and a <code>48&times;48</code>
            letter-center heatmap. Training data comes entirely from clean Greek papyrus layouts in the
            <a href="https://doi.org/10.5281/zenodo.13825618">HomerComp dataset</a> (ICDAR 2023 Competition on Detection
            and Recognition of Greek Letters on Papyri), degraded with stroke blur/erosion and <em>planted additively onto
            real scroll background noise</em> across strong and very faint signal regimes (two independent folds,
            <code>foldA</code> and <code>foldB</code>; weights on
            <a href="https://huggingface.co/lucaswiman/stichos-v1">Hugging Face: <code>lucaswiman/stichos-v1</code></a>).
          </p>

          <figure class="wide-fig">
            <img src="../../assets/images/stichos_scroll1_ocr.jpg" alt="Stichos Greek letter recognition on argus-v3 Scroll 1 decoding">
            <figcaption>
              <strong>Zero-shot check on Scroll&nbsp;1 (<code>PHercParis4 / 20230702185753</code>, <code>argus-v3</code> decoding):</strong>
              (1) raw black-ink-on-white <code>argus-v3</code> ink across a 3.0&times;3.0&nbsp;cm crop;
              (2) <code>Stichos</code> predicted strokes and letter-center peaks (orange), stripping away papyrus texture;
              (3) top-1 predicted Greek character at each detected center (red: center &ge;0.45, blue: &ge;0.22).
              With zero fine-tuning on Scroll&nbsp;1 text, <code>Stichos</code> locks onto character centers and reads clear
              sequences (e.g., <code>&Epsilon;&Rho;&Omicron;&#1017;&Omicron;</code>, <code>&Epsilon;&Nu;</code>,
              <code>&Tau;&Omicron;&Pi;</code>, <code>&Omicron;&Kappa;</code>), while still making expected single-glyph
              confusions on damaged or ligatured strokes (e.g., <code>&Omega;&rarr;&Omicron;</code>,
              <code>&Tau;&Iota;&rarr;&Pi;</code>)&mdash;which is why we use it strictly for autofocus and triage, never
              for word-level transcription.
            </figcaption>
          </figure>

          <p>
            <strong>Turning letter centers into a depth autofocus:</strong> Given a candidate 1&nbsp;cm probability map
            \\(P\\), we percentile-normalize it (<code>soft_rank</code>) and measure how much its top-40 predicted letter-center
            activations drop when \\(P\\) is diced into an <code>8&times;8</code> grid of <code>128&nbsp;px</code> tiles and
            randomly shuffled:
          </p>
          <p>$$\\text{{Stichos}}(P) = \\text{{ctr}}(P) - \\frac{{1}}{{K}} \\sum_{{s=1}}^{{K}} \\text{{ctr}}(\\text{{shuf}}_{{128}}(P; s))$$</p>
          <p>
            Fibers and speckles survive tile-shuffling (\\(\\text{{Stichos}} \\le 0\\)), while coherent lines of Greek letters
            collapse when scrambled (\\(\\text{{Stichos}} \\in [+0.08, +0.28]\\)). Probing candidate Z-offsets
            (<code>&plusmn;96&nbsp;&mu;m</code> in 4-plane steps) &times; both surface polarities (<code>up</code> /
            <code>down</code>) on up to six 1&nbsp;cm windows automatically snaps onto the true writing plane.
          </p>

          <div class="Toast Toast--warn">
            <strong>One practical pitfall we had to guard against:</strong>
            <p>
              Because <code>soft_rank</code> stretches every patch's top percentiles to <code>[0, 1]</code>, a completely
              empty or wrong-polarity slab (<code>p99 &lt; 0.4</code>, <code>ink &lt; 0.3%</code>) can occasionally get
              amplified into faint speckles that outscore a noisy real sheet. Masking per-depth non-void CT
              (<code>ct &gt; 5</code>), bounding the search to <code>&plusmn;96&nbsp;&mu;m</code>, and penalizing near-empty
              slabs (<code>p99 &lt; 0.50</code> or <code>ink &lt; 0.5%</code>) eliminated these false locks cleanly.
            </p>
          </div>

          <h2>2. Prognos: Does Transductive 16-Scroll Pretraining Close the Generalization Gap?</h2>
          <p>
            Even with the right Z-depth, an ink model trained on just two or four scrolls can overfit to their beamline
            contrast and fiber pitch. Because unlabeled 3D CT from every target scroll is always available at read time,
            we asked whether <strong>transductive self-supervised pretraining across all 16 scrolls</strong> would give a
            single backbone stronger cross-scroll transfer.
          </p>
          <p>
            <strong>What the model predicts during pretraining:</strong>
            To learn papyrus and writing-surface structure directly from unlabeled 3D CT, <code>Prognos</code> trains with a
            three-term self-supervised objective aimed at the 3D writing interface (<code>EMAMomentumSSL</code> in
            <code>code/foundation/fast_ct_ops.py</code>):
          </p>
          <ol>
            <li>
              <strong>Masked central high-pass + depth-gradient reconstruction (weight <code>1.0</code>):</strong>
              Mask <code>45%</code> of <code>16&times;16</code> spatial blocks strictly on the <em>8 central writing-interface
              planes</em> (<code>z = 4..11</code>, leaving outer context planes visible) and reconstruct 16 targets inside the
              mask via Smooth&nbsp;L1 (\\(\\beta = 0.35\\)): the 8 spatial high-pass planes
              \\(x_z - \\text{{avg\\_pool}}_{{9\\times 9}}(x_z)\\) (stripping slow beamline illumination drift to focus on fine
              fiber and surface-coating relief) plus the 8 depth finite-difference planes \\(\\Delta_z x_z\\) (capturing the
              vertical transition across the writing surface).
            </li>
            <li>
              <strong>EMA-teacher view invariance + variance floor (weight <code>0.25</code>):</strong>
              Match bottleneck embeddings between the masked student view and an unmasked EMA-teacher view with independent
              <code>&plusmn;3</code>-plane Z-jitter and contrast noise (plus a VICReg \\(\\text{{ReLU}}(1 - \\sigma)\\) floor),
              building invariance to small depth offsets and scan contrast.
            </li>
            <li>
              <strong>Z-polarity classification (weight <code>0.10</code>):</strong>
              On canonically oriented Studio crops, randomly flip the 16-plane slab along Z (<code>50%</code>) and predict
              <code>up</code> vs. <code>down</code> from the pooled bottleneck, anchoring the encoder to the asymmetric
              top-vs.-bottom micro-texture of carbonized papyrus.
            </li>
          </ol>
          <p>
            We streamed <strong>319,305 fresh 320&times;320&times;16 slabs</strong> across <strong>307 / 311</strong> S3
            segments directly into an AWS Batch L40S GPU (<code>30k</code> steps in <code>8.8&nbsp;h</code>, <strong>$16.35</strong>
            total, <code>$0</code> egress) to pretrain a hybrid 3D-to-2D looped-RoPE U-Net (<code>ResUNetHybridLooped</code>:
            <code>wide_full3d</code> <code>17.84M</code> + <code>base_fast</code> <code>10.43M</code>). We then fine-tuned
            in two stages&mdash;first at <code>256&nbsp;px</code> on 6-scroll dense <code>reader-v2</code> pseudo-labels plus
            15% human labels, then expanding the field of view to <strong><code>384&times;384&nbsp;px</code></strong> (~3.7&nbsp;mm,
            spanning multiple letters) via <strong>2D-YaRN</strong> with calibrated hard-negative BCE+Dice and weight-space
            Model Souping&mdash;while keeping <code>PHerc0841</code> and <code>PHerc1447 w058/w060</code> 100% held out for
            zero-leakage evaluation:
          </p>

          <table>
            <thead>
              <tr>
                <th>Model (Zero-Shot Benchmark &mdash; Zero 0841/1447 Labels)</th>
                <th class="num">PHerc0841 AP/AUC</th>
                <th class="num">1447 w058 AP/AUC</th>
                <th class="num">1447 w060 AP/AUC</th>
                <th class="num">Macro AP / AUC</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Matched Scratch <code>wide_full3d</code> (no SSL pretraining)</td>
                <td class="num">0.7209 / 0.8168</td>
                <td class="num">0.6634 / 0.8161</td>
                <td class="num">0.5422 / 0.7341</td>
                <td class="num">0.6422 / 0.7890</td>
              </tr>
              <tr>
                <td>Published <code>argus-v3</code> (256px, 8&times; TTA)</td>
                <td class="num">&mdash;</td>
                <td class="num">0.7429 / 0.8736</td>
                <td class="num">0.6359 / 0.7863</td>
                <td class="num">&mdash;</td>
              </tr>
              <tr>
                <td><code>base_fast</code> <code>soup3</code> (10.43M, 384px 2D-YaRN)</td>
                <td class="num">0.7423 / 0.8351</td>
                <td class="num">0.7115 / 0.8466</td>
                <td class="num"><strong>0.6432 / 0.8058</strong></td>
                <td class="num">0.6990 / 0.8292</td>
              </tr>
              <tr>
                <td><code>wide_full3d</code> <code>soup3</code> (17.84M, 384px 2D-YaRN)</td>
                <td class="num"><strong>0.7618 / 0.8477</strong></td>
                <td class="num"><strong>0.7198 / 0.8597</strong></td>
                <td class="num">0.6221 / 0.7869</td>
                <td class="num">0.7012 / 0.8314</td>
              </tr>
              <tr>
                <td><strong>Prognos Cross-Backbone (50% <code>wide</code> + 50% <code>base</code>)</strong></td>
                <td class="num">0.7565 / 0.8438</td>
                <td class="num">0.7188 / 0.8569</td>
                <td class="num">0.6379 / 0.8002</td>
                <td class="num"><strong>0.7044 / 0.8336</strong></td>
              </tr>
            </tbody>
          </table>

          <p>
            <strong>The honest verdict:</strong> 16-scroll pretraining clearly helps&mdash;lifting Macro AP by
            <strong><code>+0.059</code></strong> over the identical from-scratch architecture and slightly edging out
            <code>argus-v3</code> on faint-ink <code>PHerc1447 w060</code> AP/AUC. After locking the recipe, we trained
            production <code>Prognos</code> on all 3,674 human-annotated tiles across all 4 labeled scrolls
            (<code>PHerc0814</code>, <code>PHerc0841</code>, <code>PHerc0009B</code>, <code>PHerc1447</code>) plus the
            6-scroll dense pack (weights + 16-scroll SSL encoders on
            <a href="https://huggingface.co/lucaswiman/prognos-v1">Hugging Face: <code>lucaswiman/prognos-v1</code></a>). Yet when you actually inspect the decoded wraps by eye, <strong><code>argus-v3</code>
            still produces sharper, more continuous strokes on essentially every scroll</strong>. Pixel-level AP on sparse
            crops does not yet equal visual legibility&mdash;so for reading scrolls today, <code>argus-v3</code> focused by
            <code>Stichos</code> is clearly the right primary output, with <code>Prognos</code> kept alongside it as our
            pretraining baseline.
          </p>

          <h2 id="scroll-pdfs">3. Running the Pipeline Across All {n_scrolls} Public Scrolls ({n_segs} Segments)</h2>
          <p>
            Putting the pieces together, every public S3 surface volume runs through the same five-step pipeline
            (<code>code/foundation/infer_unread_scroll.py</code>): stream directly from S3 and resample to isotropic
            <code>9.6&nbsp;&mu;m</code> &rarr; autofocus Z-depth and polarity with <code>Stichos</code> &rarr; decode with
            <code>argus-v3</code> and <code>Prognos</code> &rarr; rank 1&nbsp;cm regions with <code>Stichos</code> &rarr;
            package into the interactive explorer and wrap-ordered black-and-white <code>argus-v3</code> PDFs.
          </p>
          <p>
            We ran the full sweep across all <strong>{n_segs} segments ({tot_cm2:,.1f}&nbsp;cm&sup2; valid papyrus,
            {len(errors)} errors)</strong> on AWS Batch, and then re-decoded all cropped segments across the <strong>5
            strictly zero-label scrolls</strong> (<code>PHerc1667</code> and <code>PHerc0306B</code>, joining already-uncropped
            <code>PHerc0211</code>, <code>PHerc0343</code>, and <code>PHerc0800</code>) at <strong>100% full uncropped
            resolution</strong> locally on our DGX Spark GB10. On the other 9 scrolls, segments exceeding
            <code>6144&times;6144&nbsp;px</code> (~<code>5.9&times;5.9&nbsp;cm</code>) kept the center-crop cap from the
            AWS sweep ({n_cropped} of {n_segs} segments; flagged explicitly in the explorer header).
          </p>

          <table>
            <thead>
              <tr>
                <th>Scroll</th>
                <th class="num">Segs</th>
                <th class="num">Area (cm&sup2;)</th>
                <th class="num">Segs &ge;0.08</th>
                <th class="num">argus-v3 mean (max)</th>
                <th class="num">Prognos mean (max)</th>
                <th>Scroll PDF</th>
              </tr>
            </thead>
            <tbody>
              {scroll_table_html}
            </tbody>
          </table>

          <h2>4. Selected Excerpts from the 5 Strictly Zero-Label Scrolls</h2>
          <p>
            To evaluate behavior on scrolls that contributed <strong>zero labels of any kind</strong> to <code>Prognos</code>
            supervised training&mdash;neither human ink labels nor <code>reader-v2</code> pseudo-labels (excluding Scroll&nbsp;1 /
            <code>PHercParis4</code>)&mdash;below are black-and-white comparisons of <strong><code>argus-v3</code></strong> and
            <strong>Prognos</strong> across <code>PHerc1667</code>, <code>PHerc0211</code>, <code>PHerc0343</code>,
            <code>PHerc0306B</code>, and <code>PHerc0800</code>, with the top-2 <code>Stichos</code> 1&nbsp;cm zooms underneath.
          </p>

          {excerpts_html}

          <h2>5. Takeaways &amp; What&rsquo;s Next</h2>
          <ul>
            <li><strong>Label-free OCR autofocus works right out of the box:</strong> <code>Stichos</code> reliably locks onto the right Z-plane and surface normal across diverse synchrotron scans without needing a single target-scroll ink label, immediately improving what you get out of existing ink models like <code>argus-v3</code>.</li>
            <li><strong>Multi-scroll SSL clearly helps, but visual sharpness still lags <code>argus-v3</code>:</strong> transductive pretraining on the 3D writing interface delivers a large <code>+0.059</code> Macro AP jump over training from scratch, yet <code>argus-v3</code> still resolves cleaner, more continuous letter strokes visually. Understanding and closing that gap between pixel-level AP and stroke continuity is our main modeling question next.</li>
            <li><strong>Next steps:</strong> investigate why <code>argus-v3</code> preserves sharper stroke topology than <code>Prognos</code> (receptive field, loss weighting, or dense pseudo-label calibration), use <code>Stichos</code>-selected high-confidence regions for label-free test-time adaptation on unread scrolls, and expand uncropped decoding as new public scroll segments land on S3.</li>
          </ul>

          <details style="margin-top:1.5rem">
            <summary style="cursor:pointer;color:var(--link);font-weight:700">Appendix: Earlier Negative Experiments, Pipeline &amp; Dataset Footprint ({n_segs} segments, {storage['total_pixels']/1e9:.2f}B pixels)</summary>
            <p style="margin-top:0.75rem;font-size:0.92rem;color:var(--muted)">
              <strong>Curvature &amp; surface-relief pretraining (dropped):</strong> Earlier we tested predicting
              rank-normalized local curvature and surface relief from 3-plane CT crops (<code>code/foundation/plane_joint.py</code>).
              Although both CT geometry losses dropped steadily during pretraining, frozen-probe evaluations showed they did
              not transfer to ink detection&mdash;Scroll&nbsp;1 local ink ranking stayed near chance and a frozen random
              encoder was competitive on the geometry probes&mdash;so we replaced them with the masked central
              high-pass + depth-gradient + EMA-invariance objective in Section&nbsp;2.
            </p>
            <div class="pipeline-box" style="margin-top:0.75rem">Public S3 OME-Zarr (2.4–9.6 um, variable Z-depth &amp; orientation)
   |  1. Tiled direct streaming ($0 egress) + exact 9.6 um isotropic resampling
   v
(K, H, W) uint8 surface volume @ 9.6 um (full uncropped for zero-label scrolls; 6144px cap on others)
   |  2. Label-free Depth &amp; Z-Normal Polarity Ranging (Stichos foldA + foldB)
   |     Scans candidate Z-offsets (+-96 um, step 4) x {{up, down}} on up to 6 x 1 cm probes
   |     Gated by non-void CT mask + minimum ink signal (p99 &gt;= 0.50, ink &gt;= 0.5%)
   v
Optimal 16-plane slab (16, H, W) @ (best_z0, best_order)
   |  3. Seamless sliding-window inference (Hann overlap)
   +---&gt; argus-v3 (256px hybrid 3D-stem/2D-UNet, exact robust MAD + 17-plane FWD)
   +---&gt; Prognos: 50% wide_full3d (17.8M, 2-soup) + 50% base_fast (10.4M, 3-soup, 384px 2D-YaRN)
   v
4. Full-canvas Stichos triage (1024x1024 1 cm frames, stride 512) -&gt; top stroke/letter regions
5. Archival: uint8 maps_u8.npz (S3) + B&amp;W WebP explorer + wrap-ordered full-page argus-v3 PDFs</div>
            <table>
              <thead>
                <tr>
                  <th>Artifact</th>
                  <th class="num">Size ({n_segs} segs)</th>
                  <th>Contents &amp; Format</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Whole-Scroll Explorer WebP maps</strong></td>
                  <td class="num"><strong>{fmt_bytes(explorer_bytes)}</strong></td>
                  <td>All {n_segs} segments &times; 2 models (<code>argus-v3</code>, <code>Prognos</code>), grayscale WebP (up to 2048&ndash;2560&nbsp;px on uncropped zero-label wraps, 1280&nbsp;px for other <code>Stichos &ge; 0.08</code> segments, 640&nbsp;px otherwise).</td>
                </tr>
                <tr>
                  <td><strong>14 Per-Scroll Folio PDFs</strong></td>
                  <td class="num"><strong>{fmt_bytes(tot_pdf_bytes)}</strong></td>
                  <td>Cover index + 1 clean full-page black-and-white decoded <code>argus-v3</code> plate per segment (325 pages total, ordered in physical wrap/spatial sequence, up to 2200&nbsp;px long edge).</td>
                </tr>
                <tr>
                  <td><strong>Full-res <code>maps_u8.npz</code> archive</strong></td>
                  <td class="num"><strong>{fmt_bytes(storage['maps_u8_npz_bytes'])}</strong></td>
                  <td>Compressed <code>uint8</code> probability maps + non-void mask at full 9.6&nbsp;&mu;m resolution.</td>
                </tr>
              </tbody>
            </table>
          </details>
        </div>
      </article>
    </div>
  </main>

  <footer class="site-footer">
    <div class="wrapper">
      <ul class="social-media-list">
        <li><a href="../../index.html">Stichos Index</a></li>
        <li><a href="../../viewer/index.html">Whole-Scroll Explorer</a></li>
        <li><a href="https://github.com/lucaswiman/stichos">GitHub</a></li>
        <li><a href="https://lucaswiman.github.io/">lucaswiman.github.io</a></li>
      </ul>
      <p>&copy; 2026 Lucas Wiman &middot; CT source data: Vesuvius Challenge Open Data (CC BY-NC).</p>
    </div>
  </footer>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(ROOT / "outputs/s3_full_decode_v1"))
    ap.add_argument("--site-dir", default=str(ROOT / "site"))
    ap.add_argument("--hi-dim", type=int, default=1280, help="Whole-segment WebP max dim for text-detected segments (LS>=0.08)")
    ap.add_argument("--lo-dim", type=int, default=640, help="Whole-segment WebP max dim for low-signal segments (LS<0.08)")
    ap.add_argument("--min-region-score", type=float, default=0.05)
    ap.add_argument("--max-regions-per-seg", type=int, default=4)
    ap.add_argument("--max-excerpts", type=int, default=7)
    ap.add_argument("--skip-pdfs", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    site_dir = Path(args.site_dir)
    viewer_dir = site_dir / "viewer"
    maps_dir = viewer_dir / "maps"
    pdfs_dir = site_dir / "pdfs"
    excerpts_dir = site_dir / "assets/images/excerpts"
    for d in (viewer_dir, maps_dir, pdfs_dir, excerpts_dir):
        d.mkdir(parents=True, exist_ok=True)

    summaries = []
    errors = []
    seg_root = data_dir / "segments"
    for fp in sorted(seg_root.rglob("summary.json")):
        summaries.append(json.loads(fp.read_text()))
    for fp in sorted(seg_root.rglob("error.json")):
        if not (fp.parent / "summary.json").exists():
            errors.append(json.loads(fp.read_text()))

    print(f"Loaded {len(summaries)} completed summaries and {len(errors)} unresolved errors from {data_dir}", flush=True)
    storage = audit_storage(data_dir, summaries)
    (site_dir / "storage_stats.json").write_text(json.dumps(storage, indent=2))

    # Precompute spatial/wrap document rank per scroll
    doc_ranks: dict[tuple[str, str], tuple[int, str]] = {}
    tmp_by_sc: dict[str, list[dict]] = {}
    for s in summaries:
        tmp_by_sc.setdefault(s["scroll"], []).append(s)
    for sid, lst in tmp_by_sc.items():
        for rk, s in enumerate(sorted(lst, key=lambda x: _spatial_sort_info(x)[0])):
            doc_ranks[(sid, s["gid"])] = (rk, _spatial_sort_info(s)[1])

    # 1) Build compact whole-segment WebP maps for ALL 311 segments + interactive explorer data.json
    segments_meta = []
    regions = []
    by_sc: dict[str, list[dict]] = {}
    for idx, s in enumerate(summaries, 1):
        sid, gid = s["scroll"], s["gid"]
        by_sc.setdefault(sid, []).append(s)
        stem = f"{sid}_{gid}"
        doc_rk, wlbl = doc_ranks[(sid, gid)]
        seg_dir = seg_root / sid / gid
        npz_fp = seg_dir / "maps_u8.npz"
        mo, ma = s["metrics"]["ours"], s["metrics"]["argus"]
        d = s["depth_selection"]
        ours_max = float(mo["ls_max"]) if mo["n_frames"] > 0 else -1.0
        arg_max = float(ma["ls_max"]) if ma["n_frames"] > 0 else -1.0
        arg_mean = float(ma["ls_mean"]) if ma["n_frames"] > 0 else -1.0
        max_side = max(int(s["source_meta"].get("shape_96um", [0, 0, 0])[1]), int(s["source_meta"].get("shape_96um", [0, 0, 0])[2]))
        if sid in STRICT_ZERO_LABEL_SCROLLS and (arg_max >= 0.08 or ours_max >= 0.08):
            target_dim = 2560 if max_side > 14000 else (2048 if max_side > 7000 else args.hi_dim)
        else:
            target_dim = args.hi_dim if (arg_max >= 0.08 or ours_max >= 0.08) else args.lo_dim
        nw, nh, sc = export_segment_webps(npz_fp, maps_dir, stem, target_dim=target_dim)

        top_f = [
            {"x": int(fr["x"]), "y": int(fr["y"]), "score": round(float(fr["score"]), 4)}
            for fr in ma.get("top_frames", [])[: args.max_regions_per_seg]
            if float(fr["score"]) >= args.min_region_score
        ]
        prov_rank, prov_label = _provenance_info(sid)
        sm = s["source_meta"]
        sh96 = sm.get("shape_96um", [16, 0, 0])
        rsh = sm.get("raw_shape", sh96)
        pitch = float(sm.get("pitch_um", 9.6))
        full_h_96 = int(round(rsh[1] * pitch / 9.6))
        full_w_96 = int(round(rsh[2] * pitch / 9.6))
        dec_h_96, dec_w_96 = int(sh96[1]), int(sh96[2])
        is_cropped = (not bool(sm.get("uncropped_local"))) and (
            (dec_h_96 == 6144 and full_h_96 > 6144) or (dec_w_96 == 6144 and full_w_96 > 6144)
        )
        segments_meta.append({
            "scroll": sid,
            "gid": gid,
            "stem": stem,
            "wrap_label": wlbl,
            "doc_rank": doc_rk,
            "prov_rank": prov_rank,
            "prov_label": prov_label,
            "is_unread_scroll": sid in STRICT_ZERO_LABEL_SCROLLS,
            "area_cm2": float(sm["area_cm2"]),
            "dec_h": dec_h_96,
            "dec_w": dec_w_96,
            "full_h": full_h_96,
            "full_w": full_w_96,
            "is_cropped": is_cropped,
            "best_z0": int(d["best_z0"]),
            "offset_um": float(d["offset_um"]),
            "best_order": str(d["best_order"]),
            "argus_mean": round(arg_mean, 4),
            "argus_max": round(arg_max, 4),
            "ours_max": round(ours_max, 4),
            "n_hits": len(top_f),
            "webp_w": nw,
            "webp_h": nh,
            "webp_scale": round(sc, 6),
            "top_frames": top_f,
        })
        for fr in top_f:
            regions.append({
                "scroll": sid,
                "gid": gid,
                "stem": stem,
                "prov_rank": prov_rank,
                "prov_label": prov_label,
                "is_unread_scroll": sid in STRICT_ZERO_LABEL_SCROLLS,
                "x": fr["x"],
                "y": fr["y"],
                "score": fr["score"],
                "best_z0": int(d["best_z0"]),
                "offset_um": float(d["offset_um"]),
                "best_order": str(d["best_order"]),
            })
        if idx % 50 == 0 or idx == len(summaries):
            print(f"  Exported whole-segment WebPs: {idx}/{len(summaries)}", flush=True)

    explorer_bytes = sum(fp.stat().st_size for fp in maps_dir.glob("*.webp"))
    print(f"Total whole-segment WebP explorer maps ({len(summaries)*2} files): {fmt_bytes(explorer_bytes)}", flush=True)

    # 2) Build per-scroll downloadable PDFs
    pdf_sizes: dict[str, int] = {}
    pdf_labels: dict[str, str] = {}
    for sc in sorted(by_sc.keys()):
        pdf_fp = pdfs_dir / f"{sc}.pdf"
        if not args.skip_pdfs:
            build_scroll_pdf(sc, by_sc[sc], seg_root, pdf_fp)
        sz = pdf_fp.stat().st_size if pdf_fp.exists() else 0
        pdf_sizes[sc] = sz
        pdf_labels[sc] = fmt_bytes(sz)
        print(f"  Built PDF: {pdf_fp.name:18s} ({len(by_sc[sc])+1:2d} pages, {fmt_bytes(sz)})", flush=True)
    print(f"Total all {len(pdf_sizes)} scroll PDFs: {fmt_bytes(sum(pdf_sizes.values()))}", flush=True)

    regions.sort(key=lambda r: r["score"], reverse=True)
    (viewer_dir / "data.json").write_text(
        json.dumps({"segments": segments_meta, "regions": regions, "pdfs": pdf_labels}, indent=2)
    )
    (viewer_dir / "index.html").write_text(build_explorer_html())
    n_unread_regions = sum(1 for r in regions if r["is_unread_scroll"])

    # 3) Curated excerpts strictly from the 5 zero-label scrolls (neither human labels nor dense pseudo-labels)
    unread_segs = [
        s for s in summaries
        if s["scroll"] in STRICT_ZERO_LABEL_SCROLLS
        and s["metrics"]["argus"]["n_frames"] > 0
        and (seg_root / s["scroll"] / s["gid"] / "maps_u8.npz").exists()
    ]
    unread_segs.sort(
        key=lambda s: float(s["metrics"]["argus"]["ls_max"]),
        reverse=True,
    )
    picked = []
    seen_sc = set()
    for s in unread_segs:
        if s["scroll"] not in seen_sc:
            picked.append(s)
            seen_sc.add(s["scroll"])
            if len(picked) >= args.max_excerpts:
                break
    for s in unread_segs:
        if len(picked) >= args.max_excerpts:
            break
        if s not in picked:
            picked.append(s)

    featured_excerpts = []
    for s in picked:
        sid, gid = s["scroll"], s["gid"]
        _, wlbl = _spatial_sort_info(s)
        dst = excerpts_dir / f"{sid}_{gid}.jpg"
        render_bw_excerpt(s, seg_root, dst)
        mo, ma = s["metrics"]["ours"], s["metrics"]["argus"]
        d = s["depth_selection"]
        wdisp = f"{wlbl} ({gid})" if wlbl else gid
        featured_excerpts.append({
            "scroll": sid,
            "gid": wdisp,
            "stem": f"{sid}_{gid}",
            "headline": f"Peak 1 cm argus-v3 Stichos {ma['ls_max']:+.3f} ({s['source_meta']['area_cm2']:.1f} cm²)",
            "blurb": (
                f"Auto-ranged by Stichos to z0={d['best_z0']} ({d['offset_um']:+.0f} um, polarity={d['best_order']}) "
                f"across {ma['n_frames']} valid 1 cm frames. argus-v3 reached peak Stichos {ma['ls_max']:+.3f} "
                f"(mean {ma['ls_mean']:+.3f}, ink share {ma['ink_share']:.1%}) vs. Prognos {mo['ls_max']:+.3f} "
                f"(mean {mo['ls_mean']:+.3f}, ink share {mo['ink_share']:.1%})."
            ),
            "img_rel": f"../../assets/images/excerpts/{sid}_{gid}.jpg",
            "caption": f"{sid} / {wdisp}: Black-and-white full decoded segment (top) and top-2 Stichos 1 cm zooms (middle & bottom) comparing argus-v3 and Prognos.",
        })

    report_dir = site_dir / "reports/2026-11-28-prognos-stichos"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "index.html").write_text(
        build_blog_html(
            summaries, errors, storage, pdf_sizes, explorer_bytes, featured_excerpts, len(regions), n_unread_regions
        )
    )
    (site_dir / "index.html").write_text(
        build_landing_html(len(summaries), len(by_sc), storage["total_valid_cm2"], len(regions), pdf_sizes)
    )
    print(f"Built landing index ({site_dir / 'index.html'}) + research report ({report_dir / 'index.html'}) + whole-scroll explorer ({viewer_dir / 'index.html'}) + {len(pdf_sizes)} scroll PDFs!", flush=True)


if __name__ == "__main__":
    main()
