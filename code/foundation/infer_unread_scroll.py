"""End-to-end unread-scroll ink decoding pipeline: Ours (PROD_ALL_SCROLLS) + argus-v3 + 50/50 Ensemble.

Features:
  1. Accepts ANY scroll input:
       - Public S3 OME-Zarr surface volume (`--scroll SID --gid GID` or `--s3-path ...`), resampled to exact 9.6 um
       - Local pre-rendered `ct96.npy` folder (`--local-dir data/man5_MAN5_025901`)
       - Raw 3D CT + `tifxyz` mesh (`--tifxyz DIR --vol-url URL --vol-level L`) via `render_tifxyz.py`
  2. Automatic Depth-Ranging & Z-Normal Polarity Selection using LetterSeg (`foldA` + `foldB`
     arrangement contrast `ctr(P) - ctr(shuf(P))` on 1 cm 1024x1024 frames) across candidate Z offsets
     and both depth polarities (`up` / `down`).
  3. Full-canvas seamless inference at optimal `(best_z0, best_order)` with full 8x D4 TTA:
       - `ours`:     50/50 cross-backbone blend of `wide_full3d` (17.8M) + `base_fast` (10.4M) 384px 2D-YaRN soups
       - `argus`:    published `argus-v3` (256px + 8x D4 TTA, Hann stitching)
       - `ensemble`: 50/50 pixel average of `ours` and `argus`
  4. Saves float16 probability maps, grayscale JPEGs, LetterSeg label-free readability metrics (`summary.json`),
     and a 4-column visual comparison panel (`comparison_panel.jpg`) with top-2 LetterSeg 1 cm zooms.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for _p in ("code/foundation", "code/cloud", "code/unread", "code/letters_truth", "code/scoring_eval", "code/scoring_eval/hw", "code/scoring_eval/hw/idea4", "code/scorer_loss", "code/llm_labels"):
    _ps = str(ROOT / _p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from eval_256_locked import infer_seamless_256, load_model_or_soup
from fast_ct_ops import configure_cuda_fast_defaults

DEFAULT_WIDE_CKPTS = [
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_wide_full3d_st55_s0_ema.pt"),
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_wide_full3d_st75_s1_ema.pt"),
]
DEFAULT_BASE_CKPTS = [
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st55_s0_ema.pt"),
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st65_bag_s2_ema.pt"),
    str(ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st75_s1_ema.pt"),
]
FALLBACK_WIDE_CKPTS = [
    str(ROOT / "outputs/foundation/sft_256_overnight/looped384_wide_full3d_trans16_yarn_calhn_st55_s0_ema.pt"),
    str(ROOT / "outputs/foundation/sft_256_overnight/looped384_wide_full3d_trans16_yarn_calhn_st65_bag_s2_ema.pt"),
    str(ROOT / "outputs/foundation/sft_256_overnight/looped384_wide_full3d_trans16_yarn_calhn_st75_s1_ema.pt"),
]
FALLBACK_BASE_CKPTS = [
    str(ROOT / "outputs/foundation/sft_256_overnight/looped384_trans16_yarn_calhn_st55_s6_ema.pt"),
    str(ROOT / "outputs/foundation/sft_256_overnight/looped384_trans16_yarn_calhn_st65_s7_ema.pt"),
    str(ROOT / "outputs/foundation/sft_256_overnight/looped384_trans16_yarn_calhn_st75_s8_ema.pt"),
]
DEFAULT_ARGUS_CKPT = str(ROOT / "models/argus-v3/argus-v3.pth")
DEFAULT_LETTERSEG_DIR = str(ROOT / "outputs/letterseg")


def _d4_apply_2d(x: torch.Tensor, k: int) -> torch.Tensor:
    rot, flip = k % 4, k >= 4
    if flip:
        x = torch.flip(x, dims=(-1,))
    if rot:
        x = torch.rot90(x, k=rot, dims=(-2, -1))
    return x


def _d4_inv_2d(y: torch.Tensor, k: int) -> torch.Tensor:
    rot, flip = k % 4, k >= 4
    if rot:
        y = torch.rot90(y, k=-rot, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y


@torch.inference_mode()
def infer_argus_v3(
    argus_model,
    ct_16hw: np.ndarray,
    *,
    tile: int = 256,
    stride: int = 128,
    tta: int = 8,
    batch_size: int = 32,
    z_flip: bool = False,
    valid_hw: np.ndarray | None = None,
    device: str = "cuda",
) -> np.ndarray:
    """Seamless 256px argus-v3 inference with full D4 TTA (exact robust_mad + FWD=[0..15, 15])."""
    import teacher_model

    _, h, w = ct_16hw.shape
    ct_src = ct_16hw[::-1] if z_flip else ct_16hw
    # Exact argus-v3 17-plane input: [0..15, 15], reflect-padded in uint8 on CPU (handles >2.1B element wraps cleanly!)
    fwd = list(range(16)) + [15]
    pad = tile // 2
    vp_np = np.pad(ct_src[fwd], ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    _, n0, n1 = vp_np.shape
    vp_on_gpu = vp_np.size <= 1_500_000_000
    vp = torch.from_numpy(np.ascontiguousarray(vp_np)).to(device) if vp_on_gpu else None

    if valid_hw is not None:
        vpad = np.pad(valid_hw, pad, mode="reflect")
    else:
        vpad = None

    ys = list(range(0, max(1, n0 - tile + 1), stride))
    if ys[-1] + tile < n0:
        ys.append(n0 - tile)
    xs = list(range(0, max(1, n1 - tile + 1), stride))
    if xs[-1] + tile < n1:
        xs.append(n1 - tile)
    coords = []
    for y in ys:
        for x in xs:
            if vpad is not None and not vpad[y : y + tile, x : x + tile].any():
                continue
            coords.append((y, x))
    if not coords:
        return np.zeros((h, w), dtype=np.float32)

    w1 = torch.hann_window(tile + 2, periodic=False, device=device, dtype=torch.float32)[1:-1].clamp_min(1e-3)
    win = w1[:, None] * w1[None, :]
    acc = torch.zeros((n0, n1), device=device, dtype=torch.float32)
    wsum = torch.zeros((n0, n1), device=device, dtype=torch.float32)

    step_b = max(1, batch_size // max(1, tta))
    for off in range(0, len(coords), step_b):
        batch_coords = coords[off : off + step_b]
        nb = len(batch_coords)
        if vp_on_gpu:
            patches = torch.empty((nb, 17, tile, tile), device=device, dtype=torch.uint8)
            for j, (yy, xx) in enumerate(batch_coords):
                patches[j] = vp[:, yy : yy + tile, xx : xx + tile]
        else:
            patches_np = np.empty((nb, 17, tile, tile), dtype=np.uint8)
            for j, (yy, xx) in enumerate(batch_coords):
                patches_np[j] = vp_np[:, yy : yy + tile, xx : xx + tile]
            patches = torch.from_numpy(patches_np).to(device, non_blocking=True)
        x_base = teacher_model.robust_mad(patches.float()[:, None])  # (nb, 1, 17, tile, tile)
        if tta == 1:
            x_in = x_base
        else:
            x_in = torch.cat([_d4_apply_2d(x_base, k) for k in range(tta)], dim=0)
        amp_dt = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dt):
            pr_all = argus_model(x_in)[:, 0].float().sigmoid()
        if tta == 1:
            pr = pr_all
        else:
            views = pr_all.view(tta, nb, tile, tile)
            pr = torch.zeros((nb, tile, tile), device=device, dtype=torch.float32)
            for k in range(tta):
                pr += _d4_inv_2d(views[k], k)
            pr /= float(tta)
        w_pr = pr * win.unsqueeze(0)
        for j, (yy, xx) in enumerate(batch_coords):
            acc[yy : yy + tile, xx : xx + tile] += w_pr[j]
            wsum[yy : yy + tile, xx : xx + tile] += win

    out = (acc / wsum.clamp_min(1e-6))[pad : pad + h, pad : pad + w].cpu().numpy().astype(np.float32)
    if valid_hw is not None:
        out[~valid_hw] = 0.0
    return out


def load_argus_v3(ckpt_path: str = DEFAULT_ARGUS_CKPT, device: str = "cuda"):
    import teacher_model

    d = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = teacher_model.HybridInk()
    m.load_state_dict(d["model"] if isinstance(d, dict) and "model" in d else d)
    return m.to(device).eval()


def load_letterseg_detectors(letterseg_dir: str = DEFAULT_LETTERSEG_DIR, device: str = "cuda"):
    """Load LetterSeg foldA + foldB stroke/letter arrangement-contrast detectors for label-free depth ranging."""
    import letterseg as LSM

    nets = {}
    ls_dir = Path(letterseg_dir)
    for fold in ("foldA", "foldB"):
        m = LSM.LetterSeg(load=False).to(device)
        m.load_state_dict(torch.load(ls_dir / f"{fold}.pt", map_location=device, weights_only=True))
        nets[fold] = m.eval()
    return nets


@torch.inference_mode()
def letterseg_frame_score(net, frame_1024: torch.Tensor, nshuf: int = 4) -> float:
    """Arrangement contrast on a 1024x1024 (1 cm) probability frame: ctr(P) - mean(ctr(shuf_128(P)))."""
    import pages as PG

    def _ctr(q):
        inp = PG.soft_rank(F.adaptive_avg_pool2d(q[None, None], 192)).view(1, 1, 192, 192)
        zh = net(inp)[2].float()
        return float(torch.sigmoid(zh)[0, 0].flatten().topk(40).values.mean())

    def _shuf(q, g):
        b = q.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128)
        b = b[torch.randperm(64, generator=g, device=q.device)]
        return b.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)

    base = _ctr(frame_1024)
    diffs = []
    for s in range(nshuf):
        g = torch.Generator(device=frame_1024.device)
        g.manual_seed(s)
        diffs.append(base - _ctr(_shuf(frame_1024, g)))
    return float(np.mean(diffs))


def pick_probe_frames(valid_hw: np.ndarray, max_frames: int = 6, min_valid: float = 0.75, step: int = 512) -> list[tuple[int, int]]:
    """Select well-spread 1024x1024 (1 cm) valid windows across a canvas for fast depth ranging."""
    h, w = valid_hw.shape
    cands = []
    for y in range(0, max(1, h - 1024 + 1), step):
        for x in range(0, max(1, w - 1024 + 1), step):
            if y + 1024 > h or x + 1024 > w:
                continue
            vf = float(valid_hw[y : y + 1024, x : x + 1024].mean())
            if vf >= min_valid:
                cands.append((vf, y, x))
    if not cands and h >= 1024 and w >= 1024:
        # Relax threshold for narrow/irregular segments
        for y in range(0, h - 1024 + 1, 256):
            for x in range(0, w - 1024 + 1, 256):
                vf = float(valid_hw[y : y + 1024, x : x + 1024].mean())
                if vf >= 0.45:
                    cands.append((vf, y, x))
    if not cands:
        return []
    # Spread evenly across spatial order
    cands_xy = sorted(cands, key=lambda t: (t[1], t[2]))
    if len(cands_xy) <= max_frames:
        return [(y, x) for _, y, x in cands_xy]
    idxs = np.linspace(0, len(cands_xy) - 1, max_frames).round().astype(int)
    return [(cands_xy[i][1], cands_xy[i][2]) for i in idxs]


def score_full_map_letterseg(prob_hw: np.ndarray, valid_hw: np.ndarray, nets: dict, step: int = 512, min_valid: float = 0.75, device: str = "cuda") -> dict:
    """Compute label-free LetterSeg readability metrics across all valid 1 cm frames of a probability map."""
    h, w = prob_hw.shape
    frames = []
    for y in range(0, max(1, h - 1024 + 1), step):
        for x in range(0, max(1, w - 1024 + 1), step):
            if y + 1024 <= h and x + 1024 <= w and float(valid_hw[y : y + 1024, x : x + 1024].mean()) >= min_valid:
                frames.append((y, x))
    if not frames and h >= 1024 and w >= 1024:
        frames = pick_probe_frames(valid_hw, max_frames=12, min_valid=0.45, step=256)
    ink_share = float((prob_hw[valid_hw] > 0.5).mean()) if valid_hw.any() else 0.0
    mean_prob = float(prob_hw[valid_hw].mean()) if valid_hw.any() else 0.0
    if not frames:
        return {"n_frames": 0, "ls_mean": float("nan"), "lsA": float("nan"), "lsB": float("nan"), "ls_max": float("nan"), "frac_ge_010": 0.0, "frac_ge_015": 0.0, "ink_share": ink_share, "mean_prob": mean_prob, "top_frames": []}

    t_map = torch.from_numpy(np.nan_to_num(prob_hw, nan=0.0).astype(np.float32)).to(device)
    sc_a, sc_b = [], []
    for y, x in frames:
        fr = t_map[y : y + 1024, x : x + 1024]
        sc_a.append(letterseg_frame_score(nets["foldA"], fr, nshuf=4))
        sc_b.append(letterseg_frame_score(nets["foldB"], fr, nshuf=4))
    a = np.asarray(sc_a, dtype=np.float32)
    b = np.asarray(sc_b, dtype=np.float32)
    ab = 0.5 * (a + b)
    order = np.argsort(-ab)
    top_frames = []
    for idx in order:
        y, x = frames[int(idx)]
        # Non-overlapping top frames for visual gallery
        if all(abs(y - fy) >= 768 or abs(x - fx) >= 768 for _, fy, fx in top_frames):
            top_frames.append((float(ab[idx]), int(y), int(x)))
            if len(top_frames) == 4:
                break
    return {
        "n_frames": len(frames),
        "ls_mean": round(float(ab.mean()), 4),
        "lsA": round(float(a.mean()), 4),
        "lsB": round(float(b.mean()), 4),
        "ls_max": round(float(ab.max()), 4),
        "ls_p90": round(float(np.percentile(ab, 90)), 4),
        "frac_ge_010": round(float((ab >= 0.10).mean()), 4),
        "frac_ge_015": round(float((ab >= 0.15).mean()), 4),
        "ink_share": round(ink_share, 4),
        "mean_prob": round(mean_prob, 4),
        "top_frames": [{"score": round(s, 4), "y": y, "x": x} for s, y, x in top_frames],
    }


def _resample_zarr_volume_to_96um(
    s3_path: str,
    pitch_um: float,
    level: int,
    z_stride: int,
    max_canvas_px: int = 8192,
    crop_box: tuple[int, int, int, int] | None = None,
    z_half_span_96: int = 22,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stream an S3 OME-Zarr surface volume and resample to exact 9.6 um isotropic `(K, H, W)` uint8."""
    import s3fs
    from pretrain_16scroll_256_job import _open_s3_zarr_group

    fs = s3fs.S3FileSystem(anon=True, asynchronous=True)
    full_path = s3_path if s3_path.startswith("vesuvius-challenge-open-data/") else f"vesuvius-challenge-open-data/{s3_path}"
    g = _open_s3_zarr_group(full_path, fs)
    arr = g[str(level)]
    z_raw, h_raw, w_raw = arr.shape
    scale_xy = pitch_um / 9.6  # output_px = raw_px * (pitch_um / 9.6)

    # Bounding box of valid papyrus via coarsest pyramid level (avoids reading empty margins!)
    keys = sorted(int(k) for k in g.array_keys() if k.isdigit())
    ca = g[str(keys[-1])] if keys else arr
    cz, ch_t, cw_t = ca.shape[0] // 2, ca.shape[1], ca.shape[2]
    if crop_box is not None:
        y0_96, y1_96, x0_96, x1_96 = crop_box
        ry0 = max(0, int(round(y0_96 / scale_xy)))
        ry1 = min(h_raw, int(round(y1_96 / scale_xy)))
        rx0 = max(0, int(round(x0_96 / scale_xy)))
        rx1 = min(w_raw, int(round(x1_96 / scale_xy)))
    else:
        # Read coarsest thumbnail in bounded stride if huge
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

        # If segment exceeds max_canvas_px in 9.6 um space, center-crop around highest-density valid region
        if max_canvas_px > 0:
            max_raw = int(round(max_canvas_px / scale_xy))
            if (ry1 - ry0) > max_raw:
                cy = int(np.median(ys) * scale_ty)
                ry0 = max(0, min(h_raw - max_raw, cy - max_raw // 2))
                ry1 = ry0 + max_raw
            if (rx1 - rx0) > max_raw:
                cx = int(np.median(xs) * scale_tx)
                rx0 = max(0, min(w_raw - max_raw, cx - max_raw // 2))
                rx1 = rx0 + max_raw

    out_h = max(384, int(round((ry1 - ry0) * scale_xy)))
    out_w = max(384, int(round((rx1 - rx0) * scale_xy)))

    # Select Z range around center covering +-z_half_span_96 planes at 9.6 um (bounded by available Z)
    step_z = float(z_stride) if z_stride > 1 else (9.6 / max(pitch_um, 4.0))
    max_k = max(16, min(2 * z_half_span_96 + 1, int(np.floor((z_raw - 1) / step_z)) + 1))
    zc = (z_raw - 1) * 0.5
    z_coords = zc + (np.arange(max_k, dtype=np.float32) - (max_k - 1) * 0.5) * step_z
    z_coords = np.clip(z_coords, 0.0, max(0.0, z_raw - 1.0))

    z_fetch_lo = max(0, int(np.floor(z_coords.min())) - (z_stride if z_stride > 1 else 1))
    z_fetch_hi = min(z_raw, int(np.ceil(z_coords.max())) + (z_stride if z_stride > 1 else 2))

    print(
        f"  [S3 LOAD] {s3_path} | raw=({z_raw},{h_raw},{w_raw}) pitch={pitch_um}um z_stride={z_stride} "
        f"-> crop_raw=[{z_fetch_lo}:{z_fetch_hi}, {ry0}:{ry1}, {rx0}:{rx1}] -> 9.6um=({max_k}, {out_h}, {out_w})",
        flush=True,
    )
    t0 = time.monotonic()
    # Tile along Y to avoid huge single-allocation RAM spikes on large canvases
    vol_96 = np.empty((max_k, out_h, out_w), dtype=np.uint8)
    raw_tile_h = 1024
    interp = cv2.INTER_AREA if scale_xy < 1.0 else cv2.INTER_LINEAR
    for ty_raw in range(ry0, ry1, raw_tile_h):
        ty_raw1 = min(ry1, ty_raw + raw_tile_h)
        y_out0 = int(round((ty_raw - ry0) * scale_xy))
        y_out1 = out_h if ty_raw1 == ry1 else int(round((ty_raw1 - ry0) * scale_xy))
        if y_out1 <= y_out0:
            continue
        raw_blk = np.asarray(arr[z_fetch_lo:z_fetch_hi, ty_raw:ty_raw1, rx0:rx1], dtype=np.uint8)
        # Resample Z
        if z_stride > 1:
            z_res = np.empty((max_k, raw_blk.shape[1], raw_blk.shape[2]), dtype=np.uint8)
            for ki, zc_i in enumerate(z_coords):
                a = max(0, int(round(zc_i - z_stride / 2)) - z_fetch_lo)
                b = min(raw_blk.shape[0], max(a + 1, a + z_stride))
                z_res[ki] = np.clip(np.rint(raw_blk[a:b].mean(axis=0)), 0, 255).astype(np.uint8)
        else:
            rel = z_coords - z_fetch_lo
            lo = np.clip(np.floor(rel).astype(np.int32), 0, raw_blk.shape[0] - 1)
            hi = np.minimum(lo + 1, raw_blk.shape[0] - 1)
            ww = (rel - lo)[:, None, None]
            z_res = np.clip(np.rint(raw_blk[lo].astype(np.float32) * (1.0 - ww) + raw_blk[hi].astype(np.float32) * ww), 0, 255).astype(np.uint8)
        # Resize XY
        th_out = y_out1 - y_out0
        for ki in range(max_k):
            if z_res.shape[1] == th_out and z_res.shape[2] == out_w:
                vol_96[ki, y_out0:y_out1] = z_res[ki]
            else:
                vol_96[ki, y_out0:y_out1] = cv2.resize(z_res[ki], (out_w, th_out), interpolation=interp)

    valid_hw = (vol_96[max_k // 2] > 5)
    meta = {
        "source": f"s3://{full_path}",
        "raw_shape": [int(z_raw), int(h_raw), int(w_raw)],
        "raw_crop": [int(ry0), int(ry1), int(rx0), int(rx1)],
        "pitch_um": float(pitch_um),
        "z_stride": int(z_stride),
        "shape_96um": [int(max_k), int(out_h), int(out_w)],
        "area_cm2": round(float(valid_hw.sum()) * (9.6e-4 ** 2), 2),
        "load_s": round(time.monotonic() - t0, 1),
    }
    print(f"  [S3 LOAD OK] shape={vol_96.shape}, valid={valid_hw.mean():.1%} ({meta['area_cm2']:.1f} cm2) in {meta['load_s']}s", flush=True)
    return vol_96, valid_hw, meta


def load_local_segment(local_dir: Path, max_canvas_px: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load local `ct96.npy` `(H, W, 16)` (or multi-Z `slab.npy` `(K, H, W)`) + `valid96.npy`."""
    t0 = time.monotonic()
    slab_fp = local_dir / "slab.npy"
    layers_fp = local_dir / "layers62.npy"
    ct_fp = local_dir / "ct96.npy"
    if slab_fp.exists():
        arr = np.load(slab_fp, mmap_mode="r")  # (K, H, W)
        vol = np.asarray(arr, dtype=np.uint8)
    elif layers_fp.exists():
        arr = np.load(layers_fp, mmap_mode="r")
        # Auto-detect (K, H, W) vs (H, W, K)
        if arr.shape[0] <= 128 and arr.shape[2] > 128:
            vol = np.asarray(arr, dtype=np.uint8)
        else:
            vol = np.ascontiguousarray(np.asarray(arr, dtype=np.uint8).transpose(2, 0, 1))
    else:
        arr = np.load(ct_fp, mmap_mode="r")  # (H, W, 16)
        vol = np.ascontiguousarray(np.asarray(arr, dtype=np.uint8).transpose(2, 0, 1))
    val_fp = local_dir / "valid96.npy"
    valid = (np.load(val_fp) > 0) if val_fp.exists() else (vol[vol.shape[0] // 2] > 5)
    # Trim empty border
    ys, xs = np.nonzero(valid)
    if len(ys) > 0:
        y0, y1 = max(0, int(ys.min()) - 16), min(vol.shape[1], int(ys.max()) + 17)
        x0, x1 = max(0, int(xs.min()) - 16), min(vol.shape[2], int(xs.max()) + 17)
        if max_canvas_px > 0:
            if (y1 - y0) > max_canvas_px:
                cy = int(np.median(ys))
                y0 = max(0, min(vol.shape[1] - max_canvas_px, cy - max_canvas_px // 2))
                y1 = y0 + max_canvas_px
            if (x1 - x0) > max_canvas_px:
                cx = int(np.median(xs))
                x0 = max(0, min(vol.shape[2] - max_canvas_px, cx - max_canvas_px // 2))
                x1 = x0 + max_canvas_px
        vol = np.ascontiguousarray(vol[:, y0:y1, x0:x1])
        valid = np.ascontiguousarray(valid[y0:y1, x0:x1])
    meta = {
        "source": str(local_dir),
        "shape_96um": list(vol.shape),
        "area_cm2": round(float(valid.sum()) * (9.6e-4 ** 2), 2),
        "load_s": round(time.monotonic() - t0, 1),
    }
    print(f"  [LOCAL LOAD OK] {local_dir} -> shape={vol.shape}, valid={valid.mean():.1%} ({meta['area_cm2']:.1f} cm2)", flush=True)
    return vol, valid, meta


def depth_range_and_polarity_scan(
    vol_khw: np.ndarray,
    valid_hw: np.ndarray,
    fast_model,
    argus_model,
    ls_nets: dict,
    depth_step: int = 4,
    max_probes: int = 6,
    max_z_offset_planes: int = 10,
    use_triton: bool = True,
    device: str = "cuda",
) -> tuple[int, str, list[dict]]:
    """Use LetterSeg stroke/letter arrangement contrast across (z0, up/down) to find optimal ink depth & Z-normal."""
    k_tot, h, w = vol_khw.shape
    z_mid = max(0, (k_tot - 16) // 2)
    # Only probe frames where the center slab actually has real CT papyrus (not out-of-volume air!)
    mid_active = valid_hw & (vol_khw[z_mid : z_mid + 16].mean(axis=0) > 5)
    probes = pick_probe_frames(mid_active, max_frames=max_probes, min_valid=0.75, step=512)
    if k_tot <= 16:
        z_cands = [0]
    else:
        # Stay within +-max_z_offset_planes (~+-96 um) of segmented surface so we don't jump wraps or into air
        lo_bound = max(0, z_mid - max_z_offset_planes)
        hi_bound = min(k_tot - 16, z_mid + max_z_offset_planes)
        lo_steps = list(range(z_mid, lo_bound - 1, -depth_step))[::-1]
        hi_steps = list(range(z_mid + depth_step, hi_bound + 1, depth_step))
        z_cands = sorted(set(lo_steps + hi_steps))
        if not z_cands:
            z_cands = [z_mid]

    if not probes:
        print(f"  [DEPTH SCAN] Canvas smaller than 1024x1024 ({h}x{w}); using default z0={z_mid}, order=up", flush=True)
        return z_mid, "up", []

    print(
        f"  [DEPTH SCAN] LetterSeg stroke-detector ranging across {len(z_cands)} depths x 2 orders "
        f"on {len(probes)} x 1cm probe frames...",
        flush=True,
    )
    t0 = time.monotonic()
    records = []
    best_score = -1e9
    best_z0, best_order = z_mid, "up"

    for z0 in z_cands:
        k_offset_um = (z0 - z_mid) * 9.6
        for order in ("up", "down"):
            z_flip = (order == "down")
            sc_ours, sc_arg, sc_ens, ink_vals, p99_vals = [], [], [], [], []
            for py, px in probes:
                sub_ct = vol_khw[z0 : z0 + 16, py : py + 1024, px : px + 1024]
                sub_v = valid_hw[py : py + 1024, px : px + 1024] & (sub_ct.max(axis=0) > 5)
                if float(sub_v.mean()) < 0.35:
                    continue
                p_o, _ = infer_seamless_256(
                    fast_model, sub_ct, crop_size=384, margin=48, stride=192, tta=1, batch_size=16, z_flip=z_flip, use_triton=use_triton, device=device
                )
                p_o = np.nan_to_num(p_o, nan=0.0)
                p_o[~sub_v] = 0.0
                if argus_model is not None:
                    p_a = infer_argus_v3(argus_model, sub_ct, tile=256, stride=128, tta=1, batch_size=24, z_flip=z_flip, valid_hw=sub_v, device=device)
                    p_e = 0.5 * p_o + 0.5 * p_a
                else:
                    p_a = p_o
                    p_e = p_o
                pv = p_e[sub_v]
                ink_vals.append(float((pv > 0.5).mean()) if pv.size else 0.0)
                p99_vals.append(float(np.percentile(pv, 99)) if pv.size else 0.0)
                for p_arr, dst in ((p_o, sc_ours), (p_a, sc_arg), (p_e, sc_ens)):
                    pt = torch.from_numpy(p_arr).to(device)
                    s_ab = 0.5 * (letterseg_frame_score(ls_nets["foldA"], pt, nshuf=2) + letterseg_frame_score(ls_nets["foldB"], pt, nshuf=2))
                    dst.append(s_ab)

            if not sc_ens:
                continue
            m_o = float(np.mean(sc_ours))
            m_a = float(np.mean(sc_arg))
            m_e = float(np.mean(sc_ens))
            mx_e = float(np.max(sc_ens))
            m_ink = float(np.mean(ink_vals))
            m_p99 = float(np.mean(p99_vals))
            rec = {
                "z0": int(z0),
                "offset_um": round(k_offset_um, 1),
                "order": order,
                "ls_ens": round(m_e, 4),
                "ls_ens_max": round(mx_e, 4),
                "ls_ours": round(m_o, 4),
                "ls_argus": round(m_a, 4),
                "ink_share": round(m_ink, 4),
                "p99": round(m_p99, 4),
            }
            records.append(rec)
            # Combine mean + 0.25*max; strongly penalize near-empty / wrong-polarity slabs
            # (p99 < 0.50 or ink < 0.005) so LetterSeg's soft_rank cannot pick pure-noise slabs
            # over real papyrus ink (verified on PHerc1667 up vs down & MANBp_w0).
            if m_p99 < 0.50 or m_ink < 0.005:
                empty_pen = -0.15
            elif m_p99 < 0.60 and m_ink < 0.010:
                empty_pen = -0.06
            else:
                empty_pen = 0.0
            # Tiny center-surface tie-breaker (-0.002 per 40um) when scores are flat/blank
            center_pen = -0.00005 * abs(k_offset_um)
            rank_score = m_e + 0.25 * mx_e + empty_pen + center_pen
            if rank_score > best_score:
                best_score = rank_score
                best_z0, best_order = z0, order
            print(
                f"    z0={z0:2d} ({k_offset_um:+6.1f} um) {order:4s} | "
                f"LetterSeg ens={m_e:+.4f} (max={mx_e:+.4f}) ours={m_o:+.4f} argus={m_a:+.4f} | ink={m_ink:.3f} p99={m_p99:.2f}",
                flush=True,
            )

    print(
        f"  [DEPTH SCAN WINNER] z0={best_z0} ({(best_z0-z_mid)*9.6:+.1f} um), order={best_order} "
        f"(done in {time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return best_z0, best_order, records


def render_comparison_panel(
    ct_mid: np.ndarray,
    valid_hw: np.ndarray,
    p_ours: np.ndarray,
    p_argus: np.ndarray,
    p_ens: np.ndarray,
    metrics: dict,
    title: str,
    out_fp: Path,
    ours_label: str = "Ours (PROD 17.8M+10.4M)",
) -> None:
    """Save a crisp 4-column visual comparison panel (CT | Ours | Argus-v3 | Ensemble) + top-2 1cm zooms."""
    h, w = ct_mid.shape
    v = valid_hw
    lo, hi = np.quantile(ct_mid[v][::7], [0.02, 0.98]) if v.any() else (0.0, 255.0)
    ct_norm = np.clip((ct_mid.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    ct_norm[~v] = 0.0

    top_f = metrics["ensemble"].get("top_frames", [])[:2]
    n_rows = 1 + len(top_f)
    fig = plt.figure(figsize=(18, 4.6 * n_rows), dpi=125, facecolor="#111111")
    gs = fig.add_gridspec(n_rows, 4, wspace=0.05, hspace=0.22)

    panels = [
        (ours_label, p_ours, metrics["ours"]),
        ("argus-v3 (256px TTA)", p_argus, metrics["argus"]),
        ("50/50 Ensemble", p_ens, metrics["ensemble"]),
    ]

    # Row 0: Full canvas (downsampled if very large for fast sharp JPEG)
    ds = max(1, max(h, w) // 1600)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(ct_norm[::ds, ::ds], cmap="gray", vmin=0, vmax=1)
    for zi, fr in enumerate(top_f):
        col = "#ffdd33" if zi == 0 else "#44ddff"
        y0, x0 = fr["y"] / ds, fr["x"] / ds
        sz = 1024.0 / ds
        ax.plot([x0, x0 + sz, x0 + sz, x0, x0], [y0, y0, y0 + sz, y0 + sz, y0], color=col, lw=1.6)
        ax.text(x0 + 8, y0 + 28, f"Z{zi+1}", color=col, fontsize=10, fontweight="bold")
    ax.set_title(f"CT Mid-Plane ({h}x{w} @ 9.6 um)", color="white", fontsize=10)
    ax.axis("off")

    for j, (name, p, met) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j + 1])
        ax.imshow(np.nan_to_num(p[::ds, ::ds], nan=0.0), cmap="inferno", vmin=0.0, vmax=1.0)
        for zi, fr in enumerate(top_f):
            col = "#ffdd33" if zi == 0 else "#44ddff"
            y0, x0 = fr["y"] / ds, fr["x"] / ds
            sz = 1024.0 / ds
            ax.plot([x0, x0 + sz, x0 + sz, x0, x0], [y0, y0, y0 + sz, y0 + sz, y0], color=col, lw=1.2, alpha=0.85)
        ax.set_title(
            f"{name}\nLS={met['ls_mean']:+.3f} (max={met['ls_max']:+.3f}) | ink={met['ink_share']:.2f}",
            color="white",
            fontsize=9.5,
        )
        ax.axis("off")

    # Zoom rows: top-2 1cm frames
    for zi, fr in enumerate(top_f):
        col = "#ffdd33" if zi == 0 else "#44ddff"
        y0, x0 = fr["y"], fr["x"]
        ax = fig.add_subplot(gs[zi + 1, 0])
        ax.imshow(ct_norm[y0 : y0 + 1024, x0 : x0 + 1024], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Zoom {zi+1} CT (1cm, y={y0}, x={x0})", color=col, fontsize=9.8)
        ax.axis("off")
        for j, (name, p, _) in enumerate(panels):
            ax = fig.add_subplot(gs[zi + 1, j + 1])
            ax.imshow(np.nan_to_num(p[y0 : y0 + 1024, x0 : x0 + 1024], nan=0.0), cmap="inferno", vmin=0.0, vmax=1.0)
            ax.set_title(f"Z{zi+1} {name.split()[0]} (ens LS={fr['score']:+.3f})", color="white", fontsize=9.8)
            ax.axis("off")

    fig.suptitle(title, color="white", fontsize=12.5, fontweight="bold", y=0.99)
    fig.savefig(out_fp, dpi=125, bbox_inches="tight", facecolor="#111111", pil_kwargs={"quality": 85})
    plt.close(fig)
    print(f"  Saved comparison panel: {out_fp} ({out_fp.stat().st_size/1024:.0f} KB)", flush=True)


def _save_preview_jpg(prob_hw: np.ndarray, out_fp: Path, max_dim: int = 4096) -> None:
    u8 = np.clip(np.nan_to_num(prob_hw, nan=0.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w = u8.shape
    if max(h, w) > max_dim:
        sc = max_dim / max(h, w)
        u8 = cv2.resize(u8, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
    Image.fromarray(u8).save(out_fp, quality=88, optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--local-dir", default="", help="Local dir with ct96.npy (and optional valid96.npy / slab.npy)")
    src.add_argument("--s3-path", default="", help="Relative path inside vesuvius-challenge-open-data")
    src.add_argument("--scroll-gid", default="", help="Manifest lookup as SCROLL/GID (e.g. PHerc1447/2025...)")
    ap.add_argument("--manifest", default=str(ROOT / "code/cloud/s3_16scroll_manifest.json"))
    ap.add_argument("--pitch-um", type=float, default=9.6)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--z-stride", type=int, default=1)
    ap.add_argument("--max-canvas-px", type=int, default=6144, help="Cap max 9.6 um dimension (0 = full segment)")
    ap.add_argument("--crop-box", default="", help="Optional 9.6 um crop y0,y1,x0,x1")
    ap.add_argument("--wide-ckpts", nargs="+", default=None)
    ap.add_argument("--base-ckpts", nargs="+", default=None)
    ap.add_argument("--argus-ckpt", default=DEFAULT_ARGUS_CKPT)
    ap.add_argument("--letterseg-dir", default=DEFAULT_LETTERSEG_DIR)
    ap.add_argument("--no-argus", action="store_true")
    ap.add_argument("--tta", type=int, default=8, choices=[1, 2, 4, 8])
    ap.add_argument("--stride-ours", type=int, default=128)
    ap.add_argument("--stride-argus", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--depth-step", type=int, default=4, help="Z step (in 9.6 um planes) for LetterSeg depth ranging")
    ap.add_argument("--max-probes", type=int, default=6)
    ap.add_argument("--skip-depth-scan", action="store_true")
    ap.add_argument("--force-order", choices=["auto", "up", "down"], default="auto")
    ap.add_argument("--compile", dest="compile_model", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile_model", action="store_false")
    ap.add_argument("--use-triton", dest="use_triton", action="store_true", default=True)
    ap.add_argument("--no-triton", dest="use_triton", action="store_false")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-npy", action="store_true", default=True)
    ap.add_argument("--no-save-npy", dest="save_npy", action="store_false")
    args = ap.parse_args()

    configure_cuda_fast_defaults()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    # Resolve model checkpoints (prefer PROD_ALL_SCROLLS when present, fallback cleanly to zero-shot soups)
    prod_wide = [p for p in DEFAULT_WIDE_CKPTS if Path(p).exists()]
    prod_base = [p for p in DEFAULT_BASE_CKPTS if Path(p).exists()]
    wide_ckpts = args.wide_ckpts or (prod_wide if len(prod_wide) >= 2 else FALLBACK_WIDE_CKPTS)
    base_ckpts = args.base_ckpts or (prod_base if len(prod_base) >= 2 else FALLBACK_BASE_CKPTS)
    model_mode = "PROD_ALL_SCROLLS" if wide_ckpts == prod_wide else "ZERO_SHOT_SOUP"

    # 1) Load volume at exact 9.6 um isotropic
    crop_box = tuple(int(x) for x in args.crop_box.split(",")) if args.crop_box else None
    if args.local_dir:
        vol_khw, valid_hw, src_meta = load_local_segment(Path(args.local_dir), max_canvas_px=args.max_canvas_px)
        seg_label = Path(args.local_dir).name
    else:
        if args.scroll_gid:
            sid, gid = args.scroll_gid.split("/", 1)
            man = json.loads(Path(args.manifest).read_text())
            matches = [s for s in man[sid] if s["gid"] == gid]
            assert matches, f"Segment {args.scroll_gid} not found in {args.manifest}"
            seg = matches[0]
            s3_path, pitch_um, level, z_stride = seg["path"], float(seg["pitch_um"]), int(seg["level"]), int(seg["z_stride"])
            seg_label = f"{sid}_{gid}"
        else:
            s3_path, pitch_um, level, z_stride = args.s3_path, args.pitch_um, args.level, args.z_stride
            seg_label = Path(s3_path).stem
        vol_khw, valid_hw, src_meta = _resample_zarr_volume_to_96um(
            s3_path, pitch_um=pitch_um, level=level, z_stride=z_stride,
            max_canvas_px=args.max_canvas_px, crop_box=crop_box,
        )

    print(f"\n=== E2E Unread Ink Decode [{seg_label}] | mode={model_mode} | tta={args.tta} ===", flush=True)
    ls_nets = load_letterseg_detectors(letterseg_dir=args.letterseg_dir, device=device)

    # 2) Load base_fast & argus-v3 first for fast LetterSeg depth-ranging & Z-polarity selection
    base_model, _ = load_model_or_soup(base_ckpts, device=device, yarn_base_grid=32)
    base_run = torch.compile(base_model, mode="default") if args.compile_model else base_model
    argus_model = None if args.no_argus else load_argus_v3(args.argus_ckpt, device=device)

    z_mid = max(0, (vol_khw.shape[0] - 16) // 2)
    if args.skip_depth_scan:
        best_z0 = z_mid
        best_order = "up" if args.force_order == "auto" else args.force_order
        depth_records = []
    else:
        best_z0, best_order, depth_records = depth_range_and_polarity_scan(
            vol_khw, valid_hw, base_run, argus_model, ls_nets,
            depth_step=args.depth_step, max_probes=args.max_probes, use_triton=args.use_triton, device=device,
        )
        if args.force_order != "auto":
            best_order = args.force_order

    z_flip = (best_order == "down")
    ct_16hw = np.ascontiguousarray(vol_khw[best_z0 : best_z0 + 16])
    # Exclude out-of-volume air pixels at the chosen Z depth so argus/LetterSeg never score black void
    valid_hw = valid_hw & (ct_16hw.max(axis=0) > 5)

    # 3) Full-canvas inference: base_fast -> argus-v3 -> wide_full3d -> Ours & Ensemble
    t_inf = time.monotonic()
    p_base, n_base = infer_seamless_256(
        base_run, ct_16hw, crop_size=384, margin=48, stride=args.stride_ours,
        tta=args.tta, batch_size=args.batch_size, mask_hw=valid_hw, z_flip=z_flip,
        use_triton=args.use_triton, device=device,
    )
    p_base = np.nan_to_num(p_base, nan=0.0)
    p_base[~valid_hw] = 0.0
    print(f"  [BASE 384px] {n_base:,} crops done in {time.monotonic()-t_inf:.1f}s", flush=True)
    del base_model, base_run
    torch.cuda.empty_cache()

    t_w = time.monotonic()
    wide_model, _ = load_model_or_soup(wide_ckpts, device=device, yarn_base_grid=32)
    wide_run = torch.compile(wide_model, mode="default") if args.compile_model else wide_model
    p_wide, n_wide = infer_seamless_256(
        wide_run, ct_16hw, crop_size=384, margin=48, stride=args.stride_ours,
        tta=args.tta, batch_size=args.batch_size, mask_hw=valid_hw, z_flip=z_flip,
        use_triton=args.use_triton, device=device,
    )
    p_wide = np.nan_to_num(p_wide, nan=0.0)
    p_wide[~valid_hw] = 0.0
    print(f"  [WIDE 384px] {n_wide:,} crops done in {time.monotonic()-t_w:.1f}s", flush=True)
    del wide_model, wide_run
    torch.cuda.empty_cache()

    p_ours = 0.5 * p_wide + 0.5 * p_base

    if argus_model is not None:
        t_a = time.monotonic()
        p_argus = infer_argus_v3(
            argus_model, ct_16hw, tile=256, stride=args.stride_argus,
            tta=args.tta, batch_size=max(args.batch_size, 24), z_flip=z_flip,
            valid_hw=valid_hw, device=device,
        )
        print(f"  [ARGUS-V3]   done in {time.monotonic()-t_a:.1f}s", flush=True)
        del argus_model
        torch.cuda.empty_cache()
    else:
        p_argus = p_ours.copy()

    p_ens = 0.5 * p_ours + 0.5 * p_argus

    # 4) Label-free LetterSeg readability evaluation on all 3 maps
    met = {
        "ours": score_full_map_letterseg(p_ours, valid_hw, ls_nets, device=device),
        "argus": score_full_map_letterseg(p_argus, valid_hw, ls_nets, device=device),
        "ensemble": score_full_map_letterseg(p_ens, valid_hw, ls_nets, device=device),
    }
    print(
        f"  [SCORES {seg_label}] "
        f"Ours LS={met['ours']['ls_mean']:+.4f} (max={met['ours']['ls_max']:+.4f}) | "
        f"Argus LS={met['argus']['ls_mean']:+.4f} (max={met['argus']['ls_max']:+.4f}) | "
        f"Ens LS={met['ensemble']['ls_mean']:+.4f} (max={met['ensemble']['ls_max']:+.4f})",
        flush=True,
    )

    # 5) Save outputs & comparison panel
    if args.save_npy:
        np.save(out_dir / "ours.npy", p_ours.astype(np.float16))
        np.save(out_dir / "argus.npy", p_argus.astype(np.float16))
        np.save(out_dir / "ensemble.npy", p_ens.astype(np.float16))
        np.save(out_dir / "valid.npy", valid_hw)
    _save_preview_jpg(p_ours, out_dir / "ours.jpg")
    _save_preview_jpg(p_argus, out_dir / "argus.jpg")
    _save_preview_jpg(p_ens, out_dir / "ensemble.jpg")
    ours_tag = "Ours (PROD 17.8M+10.4M)" if model_mode == "PROD_ALL_SCROLLS" else "Ours (ZeroShot 17.8M+10.4M)"
    render_comparison_panel(
        ct_16hw[7], valid_hw, p_ours, p_argus, p_ens, met,
        title=f"{seg_label} ({model_mode}, z0={best_z0} {(best_z0-z_mid)*9.6:+.0f}um, order={best_order}, tta={args.tta})",
        out_fp=out_dir / "comparison_panel.jpg",
        ours_label=ours_tag,
    )

    summary = {
        "segment": seg_label,
        "model_mode": model_mode,
        "wide_ckpts": [Path(p).name for p in wide_ckpts],
        "base_ckpts": [Path(p).name for p in base_ckpts],
        "argus_ckpt": Path(args.argus_ckpt).name if not args.no_argus else None,
        "source_meta": src_meta,
        "depth_selection": {
            "best_z0": int(best_z0),
            "offset_um": round((best_z0 - z_mid) * 9.6, 1),
            "best_order": best_order,
            "records": depth_records,
        },
        "metrics": met,
        "elapsed_s": round(time.monotonic() - t_all, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== FINISHED {seg_label} in {summary['elapsed_s']}s -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
