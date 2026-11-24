"""Build outputs/viz/overnight_viewer/index.html from overnight_viewer.tmpl.html and data.json (export_overnight_viewer.py).

Adds the two gallery view rectangles: Neon's w058 crop (mask median +-380 rows, +-1000 cols, h2_causality_controls.py)
and the ink-richest 720 x 1700 strip of w060 (make_overnight_figures.py search, on the exported gt.png).
usage: .venv/bin/python -I code/viz/build_overnight_viewer.py   (or code/viz/overnight_viewer.py, which runs every step)
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/viz"))
from overnight_registry import OVERLAYS  # noqa: E402

OUT = ROOT / "outputs/viz/overnight_viewer"


def richest_strip(gt, hh=720, ww=1700, step=64):
    m, ink = gt > 0, gt == 255
    best, by, bx = -1.0, m.shape[0] // 2, m.shape[1] // 2
    for y in range(hh // 2, max(hh // 2 + 1, m.shape[0] - hh // 2), step):
        for x in range(ww // 2, max(ww // 2 + 1, m.shape[1] - ww // 2), step):
            if m[y - hh // 2 : y + hh // 2, x - ww // 2 : x + ww // 2].mean() < 0.35:
                continue
            s = float(ink[y - hh // 2 : y + hh // 2, x - ww // 2 : x + ww // 2].mean())
            if s > best:
                best, by, bx = s, y, x
    return [bx - ww // 2, by - hh // 2, bx + ww // 2, by + hh // 2]


def main():
    data = json.loads((OUT / "data.json").read_text())
    w58 = data["windings"]["w058"]
    cy, cx = w58["mask_median_yx"]
    W, H = w58["size"]
    rects = {"w058_neon": [max(0, cx - 1000), max(0, cy - 380), min(W, cx + 1000), min(H, cy + 380)]}
    gt60 = np.array(Image.open(OUT / "w060" / "gt.png"))
    rects["w060_strip"] = richest_strip(gt60)
    data["rects"] = rects
    data["overlays"] = OVERLAYS
    data["letters"] = json.loads((OUT / "letters.json").read_text())
    missing = [o["id"] for o in OVERLAYS for w in ("w058", "w060") if not (OUT / w / f"m_{o['id']}.jpg").exists()]
    assert not missing, f"overlays without exported maps (run export_overnight_viewer.py): {missing}"
    tmpl = (ROOT / "code/viz/overnight_viewer.tmpl.html").read_text()
    html = tmpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    (OUT / "index.html").write_text(html)
    print("rects", rects, "->", OUT / "index.html", f"{len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
