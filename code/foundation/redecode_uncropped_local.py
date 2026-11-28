"""Re-decode cropped S3 segments at 100% full uncropped resolution on the local GPU (e.g. DGX Spark GB10).

Loads Prognos (`wide_full3d` 2-soup + `base_fast` 3-soup), compiled `argus-v3`, and `Stichos` (`foldA` + `foldB`)
once, streams ONLY the optimal 16 Z-planes (reusing verified `best_z0`/`best_order` from existing `summary.json`)
uncropped (`max_canvas_px=0`) from public S3 (`vesuvius-challenge-open-data`), and updates
`outputs/s3_full_decode_v1/segments/<scroll>/<gid>/` in place (resumable).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    "code/foundation",
    "code/cloud",
    "code/unread",
    "code/letters_truth",
    "code/scoring_eval",
    "code/scoring_eval/hw",
    "code/scoring_eval/hw/idea4",
    "code/scorer_loss",
    "code/llm_labels",
):
    _ps = str(ROOT / _p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from eval_256_locked import infer_seamless_256, load_model_or_soup
from fast_ct_ops import configure_cuda_fast_defaults
from infer_unread_scroll import (
    _save_preview_jpg,
    infer_argus_v3,
    load_argus_v3,
    load_letterseg_detectors,
    render_comparison_panel,
    score_full_map_letterseg,
)

WIDE_CKPTS = [
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_wide_full3d_st55_s0_ema.pt"),
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_wide_full3d_st75_s1_ema.pt"),
]
BASE_CKPTS = [
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st55_s0_ema.pt"),
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st65_bag_s2_ema.pt"),
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st75_s1_ema.pt"),
]
ARGUS_CKPT = str(ROOT / "models/argus-v3/argus-v3.pth")
LETTERSEG_DIR = str(ROOT / "outputs/letterseg")


def _is_cropped_summary(sum_fp: Path) -> bool:
    if not sum_fp.exists():
        return True
    d = json.loads(sum_fp.read_text())
    sm = d.get("source_meta", {})
    if sm.get("uncropped_local"):
        return False
    sh = sm.get("shape_96um", [0, 0, 0])
    rs = sm.get("raw_shape", sh)
    pitch = float(sm.get("pitch_um", 9.6))
    fh, fw = int(round(rs[1] * pitch / 9.6)), int(round(rs[2] * pitch / 9.6))
    return (sh[1] >= 6144 and fh > 6144) or (sh[2] >= 6144 and fw > 6144)


def stream_uncropped_16planes_96um(
    s3_path: str,
    pitch_um: float,
    level: int,
    z_stride: int,
    best_z0: int,
    z_half_span_96: int = 22,
) -> tuple[np.ndarray, np.ndarray, dict, int]:
    """Stream ONLY the 16 target 9.6 um Z-planes [best_z0 : best_z0+16] uncropped from S3 (~2x less S3 I/O)."""
    import s3fs
    from pretrain_16scroll_256_job import _open_s3_zarr_group

    fs = s3fs.S3FileSystem(anon=True, asynchronous=True)
    full_path = s3_path if s3_path.startswith("vesuvius-challenge-open-data/") else f"vesuvius-challenge-open-data/{s3_path}"
    g = _open_s3_zarr_group(full_path, fs)
    arr = g[str(level)]
    z_raw, h_raw, w_raw = arr.shape
    scale_xy = pitch_um / 9.6

    # Trim empty void borders via coarsest pyramid level (no max_canvas cap!)
    keys = sorted(int(k) for k in g.array_keys() if k.isdigit())
    ca = g[str(keys[-1])] if keys else arr
    cz, ch_t, cw_t = ca.shape[0] // 2, ca.shape[1], ca.shape[2]
    sy_t = max(1, ch_t // 1024)
    sx_t = max(1, cw_t // 1024)
    thumb = np.asarray(ca[cz, ::sy_t, ::sx_t], dtype=np.uint8)
    ys, xs = np.nonzero(thumb > 5)
    if len(ys) == 0:
        raise RuntimeError(f"Empty surface volume: {full_path}")
    scale_ty = h_raw / max(thumb.shape[0], 1)
    scale_tx = w_raw / max(thumb.shape[1], 1)
    ry0 = max(0, int(np.floor(ys.min() * scale_ty)) - 64)
    ry1 = min(h_raw, int(np.ceil((ys.max() + 1) * scale_ty)) + 64)
    rx0 = max(0, int(np.floor(xs.min() * scale_tx)) - 64)
    rx1 = min(w_raw, int(np.ceil((xs.max() + 1) * scale_tx)) + 64)

    out_h = max(384, int(round((ry1 - ry0) * scale_xy)))
    out_w = max(384, int(round((rx1 - rx0) * scale_xy)))

    # Match exact Z coordinate grid of `_resample_zarr_volume_to_96um`, then slice ONLY [best_z0 : best_z0+16]
    step_z = float(z_stride) if z_stride > 1 else (9.6 / max(pitch_um, 4.0))
    max_k = max(16, min(2 * z_half_span_96 + 1, int(np.floor((z_raw - 1) / step_z)) + 1))
    z_mid = max(0, (max_k - 16) // 2)
    z0_eff = max(0, min(max_k - 16, int(best_z0)))
    zc = (z_raw - 1) * 0.5
    z_coords_all = zc + (np.arange(max_k, dtype=np.float32) - (max_k - 1) * 0.5) * step_z
    z_coords_all = np.clip(z_coords_all, 0.0, max(0.0, z_raw - 1.0))
    z_coords = z_coords_all[z0_eff : z0_eff + 16]

    z_fetch_lo = max(0, int(np.floor(z_coords.min())) - (z_stride if z_stride > 1 else 1))
    z_fetch_hi = min(z_raw, int(np.ceil(z_coords.max())) + (z_stride if z_stride > 1 else 2))

    print(
        f"  [S3 LOAD 16Z] {s3_path} | raw=({z_raw},{h_raw},{w_raw}) pitch={pitch_um}um z_stride={z_stride} "
        f"-> z0={z0_eff} raw_z=[{z_fetch_lo}:{z_fetch_hi}] xy=[{ry0}:{ry1}, {rx0}:{rx1}] -> 9.6um=(16, {out_h}, {out_w})",
        flush=True,
    )
    t0 = time.monotonic()
    ct_16hw = np.empty((16, out_h, out_w), dtype=np.uint8)
    raw_tile_h = 1024
    interp = cv2.INTER_AREA if scale_xy < 1.0 else cv2.INTER_LINEAR
    for ty_raw in range(ry0, ry1, raw_tile_h):
        ty_raw1 = min(ry1, ty_raw + raw_tile_h)
        y_out0 = int(round((ty_raw - ry0) * scale_xy))
        y_out1 = out_h if ty_raw1 == ry1 else int(round((ty_raw1 - ry0) * scale_xy))
        if y_out1 <= y_out0:
            continue
        raw_blk = np.asarray(arr[z_fetch_lo:z_fetch_hi, ty_raw:ty_raw1, rx0:rx1], dtype=np.uint8)
        if z_stride > 1:
            z_res = np.empty((16, raw_blk.shape[1], raw_blk.shape[2]), dtype=np.uint8)
            for ki, zc_i in enumerate(z_coords):
                a = max(0, int(round(zc_i - z_stride / 2)) - z_fetch_lo)
                b = min(raw_blk.shape[0], max(a + 1, a + z_stride))
                z_res[ki] = np.clip(np.rint(raw_blk[a:b].mean(axis=0)), 0, 255).astype(np.uint8)
        else:
            rel = z_coords - z_fetch_lo
            lo = np.clip(np.floor(rel).astype(np.int32), 0, raw_blk.shape[0] - 1)
            hi = np.minimum(lo + 1, raw_blk.shape[0] - 1)
            ww = (rel - lo)[:, None, None]
            z_res = np.clip(
                np.rint(raw_blk[lo].astype(np.float32) * (1.0 - ww) + raw_blk[hi].astype(np.float32) * ww),
                0,
                255,
            ).astype(np.uint8)
        th_out = y_out1 - y_out0
        for ki in range(16):
            if z_res.shape[1] == th_out and z_res.shape[2] == out_w:
                ct_16hw[ki, y_out0:y_out1] = z_res[ki]
            else:
                ct_16hw[ki, y_out0:y_out1] = cv2.resize(z_res[ki], (out_w, th_out), interpolation=interp)

    valid_hw = (ct_16hw[7] > 5) & (ct_16hw.max(axis=0) > 5)
    meta = {
        "source": f"s3://{full_path}",
        "raw_shape": [int(z_raw), int(h_raw), int(w_raw)],
        "raw_crop": [int(ry0), int(ry1), int(rx0), int(rx1)],
        "pitch_um": float(pitch_um),
        "z_stride": int(z_stride),
        "shape_96um": [int(max_k), int(out_h), int(out_w)],
        "area_cm2": round(float(valid_hw.sum()) * (9.6e-4 ** 2), 2),
        "load_s": round(time.monotonic() - t0, 1),
        "uncropped_local": True,
    }
    print(f"  [S3 LOAD OK] shape={ct_16hw.shape}, valid={valid_hw.mean():.1%} ({meta['area_cm2']:.1f} cm2) in {meta['load_s']}s", flush=True)
    return ct_16hw, valid_hw, meta, z_mid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(ROOT / "code/cloud/s3_16scroll_manifest.json"))
    ap.add_argument("--out-root", default=str(ROOT / "outputs/s3_full_decode_v1/segments"))
    ap.add_argument("--scrolls", nargs="+", default=["PHerc0306B", "PHerc1667"])
    ap.add_argument("--only-gids", nargs="*", default=None)
    ap.add_argument("--tta", type=int, default=1, choices=[1, 2, 4, 8])
    ap.add_argument("--stride-ours", type=int, default=192)
    ap.add_argument("--stride-argus", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    configure_cuda_fast_defaults()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    man = json.loads(Path(args.manifest).read_text())
    out_root = Path(args.out_root)
    todo = []
    for sid in args.scrolls:
        for seg in man.get(sid, []):
            if args.only_gids and seg["gid"] not in args.only_gids:
                continue
            sum_fp = out_root / sid / seg["gid"] / "summary.json"
            if not args.force and not _is_cropped_summary(sum_fp):
                print(f"[SKIP ALREADY UNCROPPED] {sid}/{seg['gid']}", flush=True)
                continue
            todo.append({"scroll": sid, **seg})

    # Prioritize highest-signal normal-sized wraps first, then giant 25k wraps
    priority_gids = {
        "20251223230000": 0,   # PHerc1667 w031
        "20261028110559": 1,   # PHerc0306B w074
        "20251212185248": 2,   # PHerc1667 w029
        "20251208130119": 3,   # PHerc1667 w028
        "20260105050000": 4,   # PHerc1667 w032
        "20260110010000": 5,   # PHerc1667 w033
        "20260123230000": 6,   # PHerc1667 w037
        "20240304144031": 20,  # PHerc1667 w018 (24k wide)
        "20240304141531": 90,  # PHerc1667 w013 (20k wide)
        "20240304161941": 91,  # PHerc1667 w023 (25k wide)
    }
    todo.sort(key=lambda s: (priority_gids.get(s["gid"], 50), s["scroll"], s["gid"]))

    print(
        f"=== Local Uncropped Decode (16Z fast) | {len(todo)} segments | tta={args.tta} "
        f"stride={args.stride_ours}/{args.stride_argus} | gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} ===",
        flush=True,
    )
    if not todo:
        print("Nothing to decode!", flush=True)
        return

    cc_major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    use_compile = cc_major >= 8
    use_triton = cc_major >= 8

    t_load = time.monotonic()
    ls_nets = load_letterseg_detectors(letterseg_dir=LETTERSEG_DIR, device=device)
    base_model, _ = load_model_or_soup(BASE_CKPTS, device=device, yarn_base_grid=32)
    base_run = torch.compile(base_model, mode="default") if use_compile else base_model
    wide_model, _ = load_model_or_soup(WIDE_CKPTS, device=device, yarn_base_grid=32)
    wide_run = torch.compile(wide_model, mode="default") if use_compile else wide_model
    argus_model = load_argus_v3(ARGUS_CKPT, device=device)
    argus_run = torch.compile(argus_model, mode="default") if use_compile else argus_model
    print(f"Loaded & wrapped all models in {time.monotonic() - t_load:.1f}s (compile={use_compile})", flush=True)

    t_all = time.monotonic()
    for idx_i, seg in enumerate(todo, 1):
        sid, gid = seg["scroll"], seg["gid"]
        seg_dir = out_root / sid / gid
        seg_dir.mkdir(parents=True, exist_ok=True)
        prev_sum_fp = seg_dir / "summary.json"
        prev_sum = json.loads(prev_sum_fp.read_text()) if prev_sum_fp.exists() else {}
        prev_depth = prev_sum.get("depth_selection", {})
        best_z0 = int(prev_depth.get("best_z0", 6))
        best_order = str(prev_depth.get("best_order", "up"))
        depth_records = prev_depth.get("records", [])

        t0 = time.monotonic()
        print(f"\n[{idx_i}/{len(todo)}] === Uncropped Decode: {sid}/{gid} (reusing z0={best_z0}, {best_order}) ===", flush=True)

        ct_16hw, valid_hw, src_meta, z_mid = stream_uncropped_16planes_96um(
            seg["path"],
            pitch_um=float(seg["pitch_um"]),
            level=int(seg["level"]),
            z_stride=int(seg["z_stride"]),
            best_z0=best_z0,
        )
        z_flip = best_order == "down"

        t_b = time.monotonic()
        p_base, n_base = infer_seamless_256(
            base_run,
            ct_16hw,
            crop_size=384,
            margin=48,
            stride=args.stride_ours,
            tta=args.tta,
            batch_size=args.batch_size,
            mask_hw=valid_hw,
            z_flip=z_flip,
            use_triton=use_triton,
            device=device,
        )
        p_base = np.nan_to_num(p_base, nan=0.0)
        p_base[~valid_hw] = 0.0

        t_w = time.monotonic()
        p_wide, n_wide = infer_seamless_256(
            wide_run,
            ct_16hw,
            crop_size=384,
            margin=48,
            stride=args.stride_ours,
            tta=args.tta,
            batch_size=args.batch_size,
            mask_hw=valid_hw,
            z_flip=z_flip,
            use_triton=use_triton,
            device=device,
        )
        p_wide = np.nan_to_num(p_wide, nan=0.0)
        p_wide[~valid_hw] = 0.0
        p_ours = 0.5 * p_wide + 0.5 * p_base
        del p_wide, p_base

        t_a = time.monotonic()
        p_argus = infer_argus_v3(
            argus_run,
            ct_16hw,
            tile=256,
            stride=args.stride_argus,
            tta=args.tta,
            batch_size=args.batch_size,
            z_flip=z_flip,
            valid_hw=valid_hw,
            device=device,
        )
        p_ens = 0.5 * p_ours + 0.5 * p_argus
        t_inf_end = time.monotonic()

        met = {
            "ours": score_full_map_letterseg(p_ours, valid_hw, ls_nets, device=device),
            "argus": score_full_map_letterseg(p_argus, valid_hw, ls_nets, device=device),
            "ensemble": score_full_map_letterseg(p_ens, valid_hw, ls_nets, device=device),
        }

        _save_preview_jpg(p_ours, seg_dir / "ours.jpg", max_dim=6144)
        _save_preview_jpg(p_argus, seg_dir / "argus.jpg", max_dim=6144)
        _save_preview_jpg(p_ens, seg_dir / "ensemble.jpg", max_dim=6144)
        render_comparison_panel(
            ct_16hw[7],
            valid_hw,
            p_ours,
            p_argus,
            p_ens,
            met,
            title=f"{sid}_{gid} (Prognos + argus-v3 uncropped, z0={best_z0} {(best_z0 - z_mid) * 9.6:+.0f}um, order={best_order}, tta={args.tta})",
            out_fp=seg_dir / "comparison_panel.jpg",
        )

        # Write maps_u8.npz and summary.json atomically
        tmp_npz = seg_dir / "maps_u8.tmp.npz"
        np.savez_compressed(
            tmp_npz,
            ours=np.clip(np.rint(p_ours * 255.0), 0, 255).astype(np.uint8),
            argus=np.clip(np.rint(p_argus * 255.0), 0, 255).astype(np.uint8),
            ensemble=np.clip(np.rint(p_ens * 255.0), 0, 255).astype(np.uint8),
            valid=valid_hw.astype(np.uint8),
        )
        tmp_npz.replace(seg_dir / "maps_u8.npz")

        summary = {
            "scroll": sid,
            "gid": gid,
            "source_meta": src_meta,
            "depth_selection": {
                "best_z0": int(best_z0),
                "z_mid": int(z_mid),
                "offset_um": round((best_z0 - z_mid) * 9.6, 1),
                "best_order": best_order,
                "records": depth_records,
            },
            "timing_s": {
                "base": round(t_w - t_b, 1),
                "wide": round(t_a - t_w, 1),
                "argus": round(t_inf_end - t_a, 1),
                "total": round(time.monotonic() - t0, 1),
            },
            "tiles": {"base": int(n_base), "wide": int(n_wide)},
            "metrics": met,
            "config": {
                "max_canvas_px": 0,
                "tta": args.tta,
                "stride_ours": args.stride_ours,
                "stride_argus": args.stride_argus,
            },
        }
        tmp_sum = seg_dir / "summary.tmp.json"
        tmp_sum.write_text(json.dumps(summary, indent=2))
        tmp_sum.replace(seg_dir / "summary.json")

        print(
            f"  [DONE {idx_i}/{len(todo)}] {sid}/{gid} shape={p_ens.shape} | "
            f"base={t_w - t_b:.1f}s wide={t_a - t_w:.1f}s argus={t_inf_end - t_a:.1f}s tot={time.monotonic() - t0:.1f}s | "
            f"argus max={met['argus']['ls_max']:+.3f} ens max={met['ensemble']['ls_max']:+.3f} "
            f"(elapsed {(time.monotonic() - t_all) / 60:.1f}m)",
            flush=True,
        )
        del ct_16hw, valid_hw, p_ours, p_argus, p_ens
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nALL {len(todo)} UNCROPPED SEGMENTS COMPLETE in {(time.monotonic() - t_all) / 60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
