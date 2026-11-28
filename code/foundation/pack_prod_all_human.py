"""Build the PRODUCTION all-human-labels 512x512x16 training pack (`data/prod_all_human_pack/`).

WARNING: This pack intentionally includes ALL available human-annotated scrolls —
`PHerc0814`, `PHerc0009B`, `PHerc0841` (Studio + w00), and `PHerc1447` (w058 + w060) —
for PRODUCTION unread-scroll decoding ONLY (`PROD_ALL_SCROLLS`).
NEVER evaluate models trained on this pack on PHerc0841 or PHerc1447!

Output format matches `data/studio_donor_pack/` exactly:
  - cts.npy:   (N, 16, 512, 512) uint8
  - masks.npy: (N, 512, 512) uint8  (0=unknown, 1=bare, 2=ink)
  - meta.json: [{"scroll": ..., "source": ..., "is_bare": ...}, ...]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / "data/studio-training-data/donor-studio-resunet-scratch-20260926/prepared"
OUT_DIR = ROOT / "data/prod_all_human_pack"


def collect_studio_tiles(scrolls=("PHerc0814", "PHerc0009B", "PHerc0841"), max_bare_frac: float = 0.12, seed: int = 42):
    """Collect all supervised ink-bearing tiles + capped pure-bare negative tiles across Studio scrolls."""
    rng = np.random.default_rng(seed)
    ink_items = []
    bare_by_scroll: dict[str, list] = {s: [] for s in scrolls}
    ink_by_scroll: dict[str, int] = {s: 0 for s in scrolls}

    for d in sorted(STUDIO.iterdir()):
        if not (d / "ct-tiles.npy").exists() or not (d / "labels.npy").exists():
            continue
        sel = json.loads((d / "selection.json").read_text()) if (d / "selection.json").exists() else {}
        ren = json.loads((d / "render.json").read_text()) if (d / "render.json").exists() else {}
        rec = ren.get("recipe", {})
        sc = sel.get("scroll") or (rec["url"].split("amazonaws.com/")[1].split("/")[0] if "url" in rec else "")
        if sc not in scrolls:
            continue

        ct = np.load(d / "ct-tiles.npy", mmap_mode="r")
        tiles = np.load(d / "tiles.npy")
        lab_full = np.load(d / "labels.npy", mmap_mode="r")

        for ti, (y0, x0) in enumerate(tiles):
            raw_m = np.asarray(lab_full[y0 : y0 + 512, x0 : x0 + 512], dtype=np.uint8)
            if raw_m.shape != (512, 512):
                m_tile = np.zeros((512, 512), dtype=np.uint8)
                m_tile[: raw_m.shape[0], : raw_m.shape[1]] = raw_m
            else:
                m_tile = raw_m
            c1 = int((m_tile == 1).sum())
            c2 = int((m_tile == 2).sum())
            if c1 + c2 < 4000:
                continue
            ct_tile = np.asarray(ct[ti], dtype=np.uint8)  # (512, 512, 16)
            if (ct_tile[:, :, 7] > 5).mean() < 0.35:
                continue
            ct_16 = np.ascontiguousarray(ct_tile.transpose(2, 0, 1))
            if c2 >= 300:
                ink_items.append((ct_16, np.ascontiguousarray(m_tile), {"scroll": sc, "source": f"studio/{d.name}", "is_bare": False}))
                ink_by_scroll[sc] += 1
            elif c1 >= 8000 and c2 == 0:
                bare_by_scroll[sc].append((ct_16, np.ascontiguousarray(m_tile), {"scroll": sc, "source": f"studio/{d.name}", "is_bare": True}))

    out = list(ink_items)
    for sc in scrolls:
        b_list = bare_by_scroll[sc]
        if not b_list:
            continue
        cap = max(16, int(round(ink_by_scroll[sc] * max_bare_frac)))
        if len(b_list) > cap:
            idxs = rng.choice(len(b_list), size=cap, replace=False)
            b_list = [b_list[i] for i in idxs]
        out.extend(b_list)
        print(f"  [Studio {sc:10s}] ink_tiles={ink_by_scroll[sc]:4d}, bare_tiles={len(b_list):3d}", flush=True)
    return out


def collect_canvas_tiles(canvas_specs: list[tuple[str, str, Path]], stride: int = 256):
    """Slice dense 9.6 um human-labeled canvases (PHerc1447 w058/w060, PHerc0841 w00) into 512x512x16 tiles."""
    out = []
    for scroll, src_name, d in canvas_specs:
        ct = np.load(d / "ct96.npy", mmap_mode="r")  # (H, W, 16)
        lab = np.load(d / "lab96.npy", mmap_mode="r")  # (H, W)
        msk = np.load(d / "mask96.npy", mmap_mode="r")  # (H, W)
        h, w, _ = ct.shape
        n_ink, n_bare = 0, 0
        for y0 in range(0, h - 512 + 1, stride):
            for x0 in range(0, w - 512 + 1, stride):
                m_sub = np.asarray(msk[y0 : y0 + 512, x0 : x0 + 512]) > 0
                if m_sub.mean() < 0.25:
                    continue
                l_sub = np.asarray(lab[y0 : y0 + 512, x0 : x0 + 512]) > 0.5
                m_u8 = np.zeros((512, 512), dtype=np.uint8)
                m_u8[m_sub & (~l_sub)] = 1
                m_u8[m_sub & l_sub] = 2
                c2 = int((m_u8 == 2).sum())
                c1 = int((m_u8 == 1).sum())
                if c1 + c2 < 12000:
                    continue
                ct_sub = np.asarray(ct[y0 : y0 + 512, x0 : x0 + 512, :], dtype=np.uint8)
                if (ct_sub[:, :, 7] > 5).mean() < 0.50:
                    continue
                is_bare = c2 < 200
                out.append((
                    np.ascontiguousarray(ct_sub.transpose(2, 0, 1)),
                    m_u8,
                    {"scroll": scroll, "source": src_name, "is_bare": is_bare},
                ))
                if is_bare:
                    n_bare += 1
                else:
                    n_ink += 1
        print(f"  [Canvas {src_name:16s}] scroll={scroll:10s} ink_tiles={n_ink:4d}, bare_tiles={n_bare:3d}", flush=True)
    return out


def main():
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Building PRODUCTION all-human-labels pack -> {OUT_DIR} ===", flush=True)
    items = collect_studio_tiles(("PHerc0814", "PHerc0009B", "PHerc0841"), max_bare_frac=0.12, seed=42)
    items.extend(
        collect_canvas_tiles(
            [
                ("PHerc0841", "pherc0841_w00", ROOT / "data/pherc0841_w00"),
                ("PHerc1447", "pherc1447_w058", ROOT / "data/pherc1447_ymn_w058"),
                ("PHerc1447", "pherc1447_w060", ROOT / "data/pherc1447_ymn_w060"),
            ],
            stride=256,
        )
    )
    n = len(items)
    assert n > 0, "No tiles collected!"
    cts = np.lib.format.open_memmap(OUT_DIR / "cts.npy", mode="w+", dtype=np.uint8, shape=(n, 16, 512, 512))
    msks = np.lib.format.open_memmap(OUT_DIR / "masks.npy", mode="w+", dtype=np.uint8, shape=(n, 512, 512))
    meta = []
    by_sc: dict[str, int] = {}
    for i, (c, m, mt) in enumerate(items):
        cts[i] = c
        msks[i] = m
        meta.append(mt)
        by_sc[mt["scroll"]] = by_sc.get(mt["scroll"], 0) + 1
    cts.flush()
    msks.flush()
    (OUT_DIR / "meta.json").write_text(json.dumps(meta))
    gb = (cts.nbytes + msks.nbytes) / (1024 ** 3)
    print(f"=== Saved {n} tiles ({gb:.2f} GB) across {by_sc} in {time.monotonic() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
