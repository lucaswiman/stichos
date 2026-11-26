"""Stage balanced 6-scroll dense 320x320x22 paired (CT, mask) shards from domenicor046/reader-v2-labels.

Strictly excludes held-out evaluation scrolls (PHerc0841, PHerc1447, PHerc1451).
Uses local unpacked zarr labels (`data/reader_v2_labels/reader-v2-labels/`) to find chunk-aligned
ink-bearing (70%) and bare-papyrus (30%) regions, then streams ONLY those exact CT slabs from
public S3 (`s3://vesuvius-challenge-open-data/`, unsigned, $0 egress) and resamples both CT and
label masks to exact ~9.6 um isotropic spacing (`(22, 320, 320)` uint8 CT + `(320, 320)` uint8 mask).

Label convention: 0 = ignore (unsupervised/uncertain), 1 = bare papyrus, 2 = ink.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import s3fs
import zarr

ROOT = Path(__file__).resolve().parents[2]
LABELS_ROOT = ROOT / "data/reader_v2_labels"
OUT_DIR = ROOT / "data/reader_v2_256_pack"
FORBIDDEN = {"0841", "1447", "1451", "PHerc0841", "PHerc1447", "PHerc1451"}


def _open_s3_zarr_arr0(path: str, fs):
    try:
        store = zarr.storage.FsspecStore(fs, read_only=True, path=path)
        return zarr.open_group(store=store, mode="r")["0"]
    except Exception:
        return zarr.open_group(s3fs.S3Map(root=path, s3=fs, check=False), mode="r")["0"]


def _resample_ct_and_mask(
    slab_zhw: np.ndarray,
    mask_hw: np.ndarray,
    pitch_um: float,
    out_d: int = 22,
    out_hw: int = 320,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample (Z_raw, H_raw, W_raw) CT and (H_raw, W_raw) {0,1,2} mask to ~9.6 um (out_d, out_hw, out_hw)."""
    z_raw, h_raw, w_raw = slab_zhw.shape
    step_z = 9.6 / max(pitch_um, 4.0)
    zc = (z_raw - 1) * 0.5
    coords = np.clip(zc + (np.arange(out_d, dtype=np.float32) - (out_d - 1) * 0.5) * step_z, 0.0, max(0.0, z_raw - 1.0))
    lo = np.floor(coords).astype(np.int32)
    hi = np.minimum(lo + 1, z_raw - 1)
    w = (coords - lo)[:, None, None]
    z_res = np.clip(
        np.rint(slab_zhw[lo].astype(np.float32) * (1.0 - w) + slab_zhw[hi].astype(np.float32) * w),
        0,
        255,
    ).astype(np.uint8)

    if h_raw == out_hw and w_raw == out_hw:
        return np.ascontiguousarray(z_res), np.ascontiguousarray(mask_hw)

    ct_out = np.empty((out_d, out_hw, out_hw), dtype=np.uint8)
    interp = cv2.INTER_AREA if (h_raw > out_hw or w_raw > out_hw) else cv2.INTER_LINEAR
    for k in range(out_d):
        ct_out[k] = cv2.resize(z_res[k], (out_hw, out_hw), interpolation=interp)
    msk_out = cv2.resize(mask_hw, (out_hw, out_hw), interpolation=cv2.INTER_NEAREST)
    return ct_out, np.ascontiguousarray(msk_out)


def stage_scroll(
    obj: str,
    rows: list[dict],
    out_dir: Path,
    patches_per_scroll: int = 600,
    ink_frac_target: float = 0.70,
    all_natural: bool = False,
    max_per_scroll: int = 5000,
    out_d: int = 22,
    out_hw: int = 320,
    workers: int = 24,
    seed: int = 42,
):
    assert obj not in FORBIDDEN, f"LEAKAGE BLOCKED: {obj}"
    ct_fp = out_dir / f"cts_{obj}.npy"
    mk_fp = out_dir / f"masks_{obj}.npy"
    mt_fp = out_dir / f"meta_{obj}.json"
    if ct_fp.exists() and mk_fp.exists() and mt_fp.exists():
        c = np.load(ct_fp, mmap_mode="r")
        print(f"  [CACHE] {obj:8s}: {c.shape} ({ct_fp.stat().st_size/1e6:.1f} MB)", flush=True)
        return json.loads(mt_fp.read_text())

    rng = np.random.default_rng(seed + abs(hash(obj)) % 10000)
    fs = s3fs.S3FileSystem(anon=True, asynchronous=True)
    t0 = time.monotonic()

    # Deterministic holdout of 1 segment (the last sorted segment) for clean dense validation
    rows = sorted(rows, key=lambda r: r["segment"])
    val_seg = rows[-1]["segment"] if len(rows) >= 2 else ""

    n_ink_goal = int(round(patches_per_scroll * ink_frac_target))
    n_bare_goal = patches_per_scroll - n_ink_goal

    # Phase 1: Scan local label zarrs (fast local disk, 0 network!) to build chunk-aligned candidates
    ink_cands = []
    bare_cands = []
    nat_tr_by_seg: list[list] = []
    nat_va_cands: list = []

    def _scan_seg(r, step_override: int | None = None):
        seg = r["segment"]
        s3_vol = r["surface_volume_s3"].rstrip("/")
        m_um = re.search(r"(\d+\.\d+)um", s3_vol)
        pitch_um = float(m_um.group(1)) if m_um else 9.0
        raw_hw = int(round(out_hw * (9.6 / max(pitch_um, 4.0))))
        z_idx = int(r["label_z"])
        base = LABELS_ROOT / "reader-v2-labels" / obj / seg
        ink_z = zarr.open(str(base / f"{seg}_inklabels.zarr"), mode="r")["0"]
        sup_z = zarr.open(str(base / f"{seg}_supervision_mask.zarr"), mode="r")["0"]
        ink_2d = np.asarray(ink_z[z_idx], dtype=np.uint8) > 0
        sup_2d = np.asarray(sup_z[z_idx], dtype=np.uint8) > 0
        H, W = ink_2d.shape
        if H < raw_hw or W < raw_hw:
            return [], [], []

        msk_2d = np.zeros((H, W), dtype=np.uint8)
        msk_2d[sup_2d] = 1
        msk_2d[sup_2d & ink_2d] = 2

        if all_natural:
            step = step_override if step_override is not None else max(256, (raw_hw // 128) * 128)
            seg_all = []
            for y0 in range(0, H - raw_hw + 1, step):
                for x0 in range(0, W - raw_hw + 1, step):
                    sub_s = sup_2d[y0 : y0 + raw_hw : 4, x0 : x0 + raw_hw : 4]
                    if float(sub_s.mean()) < 0.70:
                        continue
                    sub_i = (sub_s & ink_2d[y0 : y0 + raw_hw : 4, x0 : x0 + raw_hw : 4])
                    is_ink = float(sub_i.mean()) >= 0.005
                    seg_all.append((seg, s3_vol, pitch_um, raw_hw, y0, x0, msk_2d[y0 : y0 + raw_hw, x0 : x0 + raw_hw].copy(), is_ink))
            return [], [], seg_all

        step = 256 if (H * W > 40_000_000) else 128
        seg_ink, seg_bare = [], []
        for y0 in range(0, H - raw_hw + 1, step):
            for x0 in range(0, W - raw_hw + 1, step):
                sub_s = sup_2d[y0 : y0 + raw_hw : 4, x0 : x0 + raw_hw : 4]
                sf = float(sub_s.mean())
                if sf < 0.78:
                    continue
                sub_i = ink_2d[y0 : y0 + raw_hw : 4, x0 : x0 + raw_hw : 4]
                if_ = float(sub_i.mean())
                if if_ >= 0.03:
                    seg_ink.append((seg, s3_vol, pitch_um, raw_hw, y0, x0, msk_2d[y0 : y0 + raw_hw, x0 : x0 + raw_hw].copy(), True))
                elif sf >= 0.85 and if_ < 0.005:
                    seg_bare.append((seg, s3_vol, pitch_um, raw_hw, y0, x0, msk_2d[y0 : y0 + raw_hw, x0 : x0 + raw_hw].copy(), False))
        return seg_ink, seg_bare, []

    for r in rows:
        seg_ink, seg_bare, seg_all = _scan_seg(r)
        if all_natural:
            rng.shuffle(seg_all)
            if r["segment"] == val_seg:
                nat_va_cands.extend(seg_all)
            elif seg_all:
                nat_tr_by_seg.append(seg_all)
        else:
            cap_i = max(8, int(np.ceil(n_ink_goal * 1.6 / max(len(rows), 1))))
            cap_b = max(6, int(np.ceil(n_bare_goal * 1.6 / max(len(rows), 1))))
            rng.shuffle(seg_ink)
            rng.shuffle(seg_bare)
            ink_cands.extend(seg_ink[:cap_i])
            bare_cands.extend(seg_bare[:cap_b])

    if all_natural:
        tot_tr = sum(len(s) for s in nat_tr_by_seg)
        if tot_tr + len(nat_va_cands) < 1000:
            # Re-scan smaller scrolls (e.g., 0343P) at tighter stride=192 for richer coverage
            nat_tr_by_seg, nat_va_cands = [], []
            for r in rows:
                _, _, seg_all = _scan_seg(r, step_override=192)
                rng.shuffle(seg_all)
                if r["segment"] == val_seg:
                    nat_va_cands.extend(seg_all)
                elif seg_all:
                    nat_tr_by_seg.append(seg_all)
        # Take up to 64 val slabs from val_seg and stratified train slabs across all train segments
        va_goal = min(64, len(nat_va_cands))
        tr_goal = max(1, max_per_scroll - va_goal)
        # Round-robin across training segments so every segment contributes evenly up to tr_goal
        tr_ordered = []
        max_len = max((len(s) for s in nat_tr_by_seg), default=0)
        for idx_k in range(max_len):
            for s in nat_tr_by_seg:
                if idx_k < len(s):
                    tr_ordered.append(s[idx_k])
        sel_va = nat_va_cands[: int(va_goal * 1.25) + 8]
        sel_tr = tr_ordered[: int(tr_goal * 1.15) + 16]
        all_sel = sel_tr + sel_va
        print(
            f"  [{obj:8s}] Natural scan ({len(rows)} segs): {len(tr_ordered)} tr + {len(nat_va_cands)} va cands -> "
            f"fetching up to {tr_goal} tr + {va_goal} va from S3...",
            flush=True,
        )
    else:
        rng.shuffle(ink_cands)
        rng.shuffle(bare_cands)
        sel_ink = ink_cands[: int(n_ink_goal * 1.2) + 8]
        sel_bare = bare_cands[: int(n_bare_goal * 1.2) + 8]
        all_sel = sel_ink + sel_bare
        print(
            f"  [{obj:8s}] Local scan ({len(rows)} segs): {len(ink_cands)} ink / {len(bare_cands)} bare cands -> "
            f"fetching up to {len(sel_ink)}+{len(sel_bare)} from S3...",
            flush=True,
        )

    # Open each segment's S3 zarr once
    zarr_cache = {}
    for s3_vol in sorted({x[1] for x in all_sel}):
        zarr_cache[s3_vol] = _open_s3_zarr_arr0(f"vesuvius-challenge-open-data/{s3_vol}", fs)

    def _fetch_one(item):
        seg, s3_vol, pitch_um, raw_hw, y0, x0, msk_crop, is_ink = item
        try:
            arr = zarr_cache[s3_vol]
            Z = arr.shape[0]
            need_z = min(Z, int(np.ceil(out_d * (9.6 / max(pitch_um, 4.0)))) + 2)
            z0 = max(0, (Z - need_z) // 2)
            slab = np.asarray(arr[z0 : z0 + need_z, y0 : y0 + raw_hw, x0 : x0 + raw_hw], dtype=np.uint8)
            mid = slab[slab.shape[0] // 2]
            if (mid > 5).mean() < 0.75 or float(mid.std()) < 4.0:
                return None
            ct_r, mk_r = _resample_ct_and_mask(slab, msk_crop, pitch_um=pitch_um, out_d=out_d, out_hw=out_hw)
            return ct_r, mk_r, {
                "scroll": f"PHerc{obj}",
                "object": obj,
                "segment": seg,
                "is_val_seg": (seg == val_seg),
                "is_bare": (not is_ink),
                "ink_px": int((mk_r == 2).sum()),
                "bare_px": int((mk_r == 1).sum()),
            }
        except Exception:
            return None

    def _collect(pool, goal, label=""):
        got = []
        next_log = 500
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for off in range(0, len(pool), workers * 2):
                if len(got) >= goal:
                    break
                futs = [ex.submit(_fetch_one, it) for it in pool[off : off + workers * 2]]
                for fu in concurrent.futures.as_completed(futs):
                    res = fu.result()
                    if res is not None:
                        got.append(res)
                        if len(got) >= next_log and goal >= 1000:
                            el = max(time.monotonic() - t0, 1e-3)
                            print(f"    [{obj:8s} {label}] {len(got)}/{goal} slabs ({len(got)*2.35/el:.1f} MB/s)", flush=True)
                            next_log += 500
                        if len(got) >= goal:
                            break
        return got[:goal]

    if all_natural:
        got_tr = _collect(sel_tr, tr_goal, label="tr")
        got_va = _collect(sel_va, va_goal, label="va")
        got = got_tr + got_va
        n_ink_actual = sum(1 for x in got if not x[2]["is_bare"])
        n_bare_actual = len(got) - n_ink_actual
    else:
        got_ink = _collect(sel_ink, n_ink_goal, label="ink")
        got_bare = _collect(sel_bare, n_bare_goal, label="bare")
        got = got_ink + got_bare
        n_ink_actual = len(got_ink)
        n_bare_actual = len(got_bare)
    assert got, f"Failed to fetch any patches for {obj}"

    cts = np.stack([x[0] for x in got], axis=0)
    mks = np.stack([x[1] for x in got], axis=0)
    metas = [x[2] for x in got]

    np.save(ct_fp, cts)
    np.save(mk_fp, mks)
    summary = {
        "object": obj,
        "scroll": f"PHerc{obj}",
        "n_total": len(got),
        "n_ink": n_ink_actual,
        "n_bare": n_bare_actual,
        "val_seg": val_seg,
        "n_val": sum(1 for m in metas if m["is_val_seg"]),
        "items": metas,
    }
    mt_fp.write_text(json.dumps(summary, indent=2))
    dt = max(time.monotonic() - t0, 1e-3)
    mb = ct_fp.stat().st_size / 1e6
    print(
        f"  [OK {obj:8s}] {cts.shape} ({n_ink_actual} ink + {n_bare_actual} bare, val_seg={summary['n_val']}) | "
        f"{mb:.1f} MB in {dt:.1f}s ({mb/dt:.1f} MB/s)",
        flush=True,
    )
    del cts, mks, got
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches-per-scroll", type=int, default=600)
    ap.add_argument("--all-natural", action="store_true", help="Stage all natural non-overlapping ink+margin+bare patches up to --max-per-scroll")
    ap.add_argument("--max-per-scroll", type=int, default=5000)
    ap.add_argument("--out-hw", type=int, default=320, help="Spatial slab size at 9.6 um (320 for 256px crops, 448 for 384px crops)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(LABELS_ROOT / "manifest.csv")))
    by_obj: dict[str, list[dict]] = {}
    for r in rows:
        assert r["object"] not in FORBIDDEN, f"Forbidden scroll in manifest: {r['object']}"
        by_obj.setdefault(r["object"], []).append(r)

    mode_str = f"all-natural max={args.max_per_scroll}/scroll" if args.all_natural else f"{args.patches_per_scroll}/scroll"
    print(f"=== Staging 6-Scroll Dense Reader-v2 Pack ({mode_str}, {args.out_hw}x{args.out_hw}x22) -> {out_dir} ===", flush=True)
    t_all = time.monotonic()
    all_meta = {}
    for obj, segs in sorted(by_obj.items()):
        all_meta[obj] = stage_scroll(
            obj, segs, out_dir,
            patches_per_scroll=args.patches_per_scroll,
            all_natural=args.all_natural,
            max_per_scroll=args.max_per_scroll,
            out_hw=args.out_hw,
            workers=args.workers,
        )
    tot_n = sum(v["n_total"] for v in all_meta.values())
    tot_gb = sum(f.stat().st_size for f in out_dir.glob("*.npy")) / (1024 ** 3)
    (out_dir / "pack_summary.json").write_text(
        json.dumps({"n_total": tot_n, "total_gb": round(tot_gb, 2), "scrolls": {k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in all_meta.items()}}, indent=2)
    )
    print(f"=== DONE: {tot_n} paired 320x320x22 dense slabs ({tot_gb:.2f} GB) in {(time.monotonic()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
