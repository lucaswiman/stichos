"""Render a crisp 3-panel visual demonstration of Stichos (LetterSeg) Greek OCR accuracy
on the argus-v3 decoding of Scroll 1 (`PHercParis4 / 20230702185753`) for Section 2 of the report.

Panels:
  1. Raw argus-v3 ink map (black ink on white papyrus, ~2.5 x 2.5 cm crop with multi-line Greek text)
  2. Stichos predicted strokes + letter-center heatmap
  3. Stichos top-1 Greek letter predictions (Α..Ω) overlaid directly on each detected letter center
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scorer_loss", "code/scoring_eval/hw", "code/scoring_eval/hw/idea4"):
    sys.path.insert(0, str(ROOT / p))

import letterseg as LS  # noqa: E402
from greek_prior_ink_exp import infer_letterseg_whole_map  # noqa: E402

LET = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ")


def _load_font(size: int, bold: bool = True):
    cands = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for fp in cands:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


@torch.inference_mode()
def main():
    device = "cpu"  # Keep GPU free for any background decode jobs; tiny ResNet-18 takes ~5s on CPU
    npz_fp = ROOT / "outputs/s3_full_decode_v1/segments/PHercParis4/20230702185753/maps_u8.npz"
    out_fp = ROOT / "site/assets/images/stichos_scroll1_ocr.jpg"
    out_fp.parent.mkdir(parents=True, exist_ok=True)

    with np.load(npz_fp) as z:
        argus = z["argus"].astype(np.float32) / 255.0

    # Pick a crisp, text-dense 3072 x 3072 (~2.95 x 2.95 cm) crop covering ~5 clear lines of Greek
    y0, x0, sz = 350, 1250, 3072
    crop = np.ascontiguousarray(argus[y0 : y0 + sz, x0 : x0 + sz])

    nets = {}
    for fold in ("foldA", "foldB"):
        m = LS.LetterSeg(load=False).to(device)
        m.load_state_dict(torch.load(ROOT / "outputs/letterseg" / f"{fold}.pt", map_location=device, weights_only=True))
        nets[fold] = m.eval()

    ink_v, _let_v, ctr4, cls4, ink4 = infer_letterseg_whole_map(nets, crop, res=192, stride=256, device=device)
    ctr = ctr4.cpu().numpy()
    cls = cls4.permute(1, 2, 0).cpu().numpy()  # (H4, W4, 24)
    ink4_np = ink4.cpu().numpy()

    # Non-max peak detection (matching export_overnight_letters.py)
    t = torch.from_numpy(ctr)[None, None]
    pk = ((t == F.max_pool2d(t, 55, 1, 27)) & (t > 0.22))[0, 0].numpy()
    ys, xs = np.nonzero(pk)
    h4, w4 = ctr.shape
    peaks = []
    for cy, cx in zip(ys.tolist(), xs.tolist()):
        a, b, c, d = max(0, cy - 16), min(h4, cy + 17), max(0, cx - 16), min(w4, cx + 17)
        sc = (cls[a:b, c:d] * ink4_np[a:b, c:d, None]).sum((0, 1))
        tot = float(sc.sum()) + 1e-8
        top = int(np.argmax(sc))
        conf = float(sc[top]) / tot
        peaks.append((cx * 4 + 2, cy * 4 + 2, LET[top], float(ctr[cy, cx]), conf))

    print(f"Detected {len(peaks)} Greek letter peaks (ctr > 0.22) in 2.46 x 2.46 cm Scroll 1 crop", flush=True)

    # Render clean 3-panel figure (1620 x 625)
    p_sz = 512
    pad = 20
    gap = 18
    hdr = 58
    cap_h = 26
    pw = 2 * pad + 3 * p_sz + 2 * gap
    ph = hdr + cap_h + p_sz + pad

    fig = Image.new("RGB", (pw, ph), (255, 255, 255))
    dr = ImageDraw.Draw(fig)
    f_title = _load_font(21, bold=True)
    f_sub = _load_font(13, bold=False)
    f_cap = _load_font(14, bold=True)
    f_glyph = _load_font(17, bold=True)

    dr.rectangle([0, 0, pw, hdr], fill=(244, 246, 248))
    dr.line([0, hdr, pw, hdr], fill=(190, 200, 210), width=2)
    dr.text((pad, 8), "Stichos (LetterSeg) Greek Letter Recognition on Scroll 1 (PHercParis4 / 20230702185753, argus-v3)", fill=(15, 25, 35), font=f_title)
    dr.text(
        (pad, 35),
        f"3.0 x 3.0 cm crop (3072 x 3072 px @ 9.6 um)  |  foldA + foldB ensemble  |  {len(peaks)} detected letter centers (ctr > 0.22)  |  zero fine-tuning on Scroll 1 text",
        fill=(75, 90, 105),
        font=f_sub,
    )

    # Panel 1: Clean black-ink-on-white argus-v3
    bw_u8 = np.clip(np.rint((1.0 - crop) * 255.0), 0, 255).astype(np.uint8)
    im1 = Image.fromarray(cv2.resize(bw_u8, (p_sz, p_sz), interpolation=cv2.INTER_AREA), mode="L").convert("RGB")

    # Panel 2: Stichos stroke prediction (dark gray) + letter-center heatmap (warm orange/red)
    ink_r = cv2.resize(ink_v.astype(np.float32), (p_sz, p_sz), interpolation=cv2.INTER_AREA)
    ctr_r = cv2.resize(ctr.astype(np.float32), (p_sz, p_sz), interpolation=cv2.INTER_LINEAR)
    ctr_n = np.clip(ctr_r / max(float(np.percentile(ctr_r, 99.5)), 0.35), 0.0, 1.0)
    # White background -> dark charcoal strokes -> vivid orange/crimson center peaks
    base = (1.0 - 0.85 * np.clip(ink_r, 0, 1))
    r_ch = np.clip(base * (1.0 - 0.15 * ctr_n) + 0.95 * ctr_n, 0, 1)
    g_ch = np.clip(base * (1.0 - 0.72 * ctr_n) + 0.28 * ctr_n, 0, 1)
    b_ch = np.clip(base * (1.0 - 0.92 * ctr_n), 0, 1)
    im2 = Image.fromarray(np.stack([r_ch, g_ch, b_ch], axis=-1).clip(0, 1).__mul__(255).astype(np.uint8))

    # Panel 3: Softened argus-v3 ink + predicted Greek letter glyphs at each detected center
    soft_bw = np.clip(np.rint((1.0 - 0.55 * crop) * 255.0), 0, 255).astype(np.uint8)
    im3 = Image.fromarray(cv2.resize(soft_bw, (p_sz, p_sz), interpolation=cv2.INTER_AREA), mode="L").convert("RGB")
    d3 = ImageDraw.Draw(im3)
    sc_xy = p_sz / float(sz)
    for x, y, ch, cval, conf in peaks:
        px = x * sc_xy
        py = y * sc_xy
        if px < 12 or px > p_sz - 12 or py < 20 or py > p_sz - 8:
            continue
        # High-confidence centers in deep crimson, moderate in cobalt blue
        col = (185, 22, 22) if cval >= 0.45 else (20, 85, 175)
        d3.ellipse([px - 2.5, py - 2.5, px + 2.5, py + 2.5], fill=col)
        # Draw crisp white halo behind Greek glyph for effortless legibility
        tx, ty = int(round(px - 6)), int(round(py - 20))
        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            d3.text((tx + ox, ty + oy), ch, fill=(255, 255, 255), font=f_glyph)
        d3.text((tx, ty), ch, fill=col, font=f_glyph)

    xs_p = [pad, pad + p_sz + gap, pad + 2 * (p_sz + gap)]
    caps = [
        "1. argus-v3 Ink Map (Scroll 1, black ink on white)",
        "2. Stichos Predicted Strokes + Letter Centers",
        "3. Stichos Predicted Greek Letters (red >=0.45, blue >=0.22)",
    ]
    for x0, im, cap in zip(xs_p, (im1, im2, im3), caps):
        dr.text((x0, hdr + 6), cap, fill=(20, 30, 40), font=f_cap)
        dr.rectangle([x0 - 1, hdr + cap_h - 1, x0 + p_sz, hdr + cap_h + p_sz], outline=(160, 170, 180))
        fig.paste(im, (x0, hdr + cap_h))

    fig.save(out_fp, quality=88, optimize=True)
    print(f"Saved {out_fp} ({out_fp.stat().st_size // 1024} KB)", flush=True)


if __name__ == "__main__":
    main()
