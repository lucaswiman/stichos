"""Fast GPU-resident sliding-window inference & locked evaluation for ResUNetHybrid checkpoints.

Mathematically identical to `infer_seamless_mad_128` in `code/foundation/h1_surface_ssl_gate.py`
(verified on CPU to < 1e-4 max logit diff) while eliminating the major bottlenecks that caused
`evaluate_ckpt_locked` to take 60–70 minutes per checkpoint on GB10:
  1. Moves each uint8 CT volume to GPU ONCE (zero per-batch CPU NumPy cropping / float32 conversion
     / synchronous H2D transfers — cuts H2D traffic from ~49 GB to ~409 MB).
  2. Coalesced 16-byte GPU patch extraction + vectorized GPU central-96 Hann accumulation via
     `index_add_` (zero Python per-tile loops; 44% less scatter traffic since border weight is 0).
  3. Single-sort `prepare_mad_dz_16_fast` (cuts 4 full sorts/batch down to 1 sort + 1 median,
     exact match to `resunet_384_wholeletter.prepare_mad_dz_16`; also supports `transductive` norm).
  4. Batched TTA (`tta` orientations concatenated into one forward pass) + static batch padding so
     `torch.compile` compiles ONCE across all tiles, surfaces, and TTA modes.
  5. `cudnn.benchmark = True`, TF32 matmul, `channels_last_3d` (NDHWC) Conv3d layout, and
     multi-tile batched inference across all 48 PHerc0841 tiles (zero 48x tail-batch stalls).
  6. Optional `--mask-only` exact filtering: skips patches whose central `[16:112, 16:112]` does
     not intersect the evaluation mask (2.00x fewer patches: 11,681 vs 23,368) with ZERO
     (bit-exact) difference on every scored pixel.

Supports `ResUNetHybridSeg`, `ResUNetHybridDeep`, and `ResUNetHybridLooped` checkpoints cleanly.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
for _p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    _ps = str(ROOT / _p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)


# ---------------------------------------------------------------------------
# 1. Mathematically-exact fast MAD + dz normalization (two modes supported)
# ---------------------------------------------------------------------------

def prepare_mad_dz_16_fast(raw_b16hw: torch.Tensor) -> torch.Tensor:
    """Single-sort GPU-friendly equivalent of `resunet_384_wholeletter.prepare_mad_dz_16`.

    Mathematically identical to:
      lo, hi = quantile(sub, 0.01), quantile(sub, 0.99)
      v = clamp(x, lo, hi)
      med = median(sub_v), mad = median(|sub_v - med|) * 1.4826
      scale = where(mad > 1.0, mad, std(sub_v).clamp_min(1.0))
      ch0 = clamp((v - med) / scale, -6, 6)
      ch1 = clamp(central_diff_edge_pad(v) / (2 * scale), -4, 4)

    Because clamping at [q01, q99] does not alter the 50th percentile (median), a single
    `torch.sort` on `sub` yields exact `lo`, `hi`, `med`, `s_clamped`, and `fallback`
    without 3 redundant sorts.
    """
    b, _, h, w = raw_b16hw.shape
    x = raw_b16hw.float().clamp(0.0, 255.0)
    sub = x[:, :, ::4, ::4].reshape(b, -1)
    n = sub.shape[1]

    # One sort gives exact q01, q99 (linear interpolation matching torch.quantile) and exact lower-median
    s = torch.sort(sub, dim=1).values
    pos_lo = 0.01 * (n - 1)
    i_lo = int(pos_lo)
    f_lo = pos_lo - i_lo
    lo_1d = s[:, i_lo] if f_lo == 0.0 else s[:, i_lo] + f_lo * (s[:, i_lo + 1] - s[:, i_lo])

    pos_hi = 0.99 * (n - 1)
    i_hi = int(pos_hi)
    f_hi = pos_hi - i_hi
    hi_1d = s[:, i_hi] if f_hi == 0.0 else s[:, i_hi] + f_hi * (s[:, i_hi + 1] - s[:, i_hi])

    lo = lo_1d.view(b, 1, 1, 1)
    hi = hi_1d.view(b, 1, 1, 1)

    s_clamped = s.clamp(min=lo_1d.unsqueeze(1), max=hi_1d.unsqueeze(1))
    # PyTorch `.median(dim=1)` returns the lower median at index (n - 1) // 2
    med_1d = s_clamped[:, (n - 1) // 2]
    med = med_1d.view(b, 1, 1, 1)
    mad = (s_clamped - med_1d.unsqueeze(1)).abs().median(dim=1).values.view(b, 1, 1, 1) * 1.4826
    fallback = s_clamped.std(dim=1).view(b, 1, 1, 1).clamp_min(1.0)
    scale = torch.where(mad > 1.0, mad, fallback)

    v = x.clamp(min=lo, max=hi)
    out = torch.empty((b, 2, 16, h, w), device=x.device, dtype=torch.float32)
    inv_scale = 1.0 / scale
    out[:, 0] = ((v - med) * inv_scale).clamp(-6.0, 6.0)

    inv_2scale = 0.5 * inv_scale
    out[:, 1, 1:-1] = ((v[:, 2:] - v[:, :-2]) * inv_2scale).clamp(-4.0, 4.0)
    out[:, 1, 0] = ((v[:, 1] - v[:, 0]) * inv_2scale[:, 0]).clamp(-4.0, 4.0)
    out[:, 1, -1] = ((v[:, -1] - v[:, -2]) * inv_2scale[:, 0]).clamp(-4.0, 4.0)
    return out


def prepare_mad_dz_16_transductive_fast(ct_b16hw: torch.Tensor) -> torch.Tensor:
    """Exact match to `h1_transductive_ssl.prepare_mad_dz_16` (3x nested median + mean abs dev)."""
    x = ct_b16hw.float()
    b, _, h, w = x.shape
    med = (
        x.median(dim=-1, keepdim=True).values
        .median(dim=-2, keepdim=True).values
        .median(dim=-3, keepdim=True).values
    )
    mad = (x - med).abs().mean(dim=(-3, -2, -1), keepdim=True).clamp_min(4.0)
    out = torch.empty((b, 2, 16, h, w), device=x.device, dtype=torch.float32)
    ch0 = ((x - med) / (1.4826 * mad)).clamp(-6.0, 6.0)
    out[:, 0] = ch0
    out[:, 1, 1:-1] = (0.5 * (ch0[:, 2:] - ch0[:, :-2])).clamp(-6.0, 6.0)
    out[:, 1, 0] = (ch0[:, 1] - ch0[:, 0]).clamp(-6.0, 6.0)
    out[:, 1, -1] = (ch0[:, -1] - ch0[:, -2]).clamp(-6.0, 6.0)
    return out


def _get_norm_fn(norm_mode: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if norm_mode == "resunet384":
        return prepare_mad_dz_16_fast
    if norm_mode == "transductive":
        return prepare_mad_dz_16_transductive_fast
    raise ValueError(f"Unknown norm_mode={norm_mode!r}; expected 'resunet384' or 'transductive'")


# ---------------------------------------------------------------------------
# 2. Coordinate grid, Hann window, and GPU-resident sliding-window inference
# ---------------------------------------------------------------------------

def compute_grid_coords(
    h: int,
    w: int,
    stride: int = 32,
    pad: int = 32,
    patch: int = 128,
    mask_hw: np.ndarray | None = None,
) -> tuple[int, int, list[tuple[int, int]]]:
    """Exact coordinate grid matching `infer_seamless_mad_128`, with optional bit-exact mask filter."""
    hp, wp = h + 2 * pad, w + 2 * pad
    ys = list(range(0, max(1, hp - patch + 1), stride))
    if ys[-1] + patch < hp:
        ys.append(hp - patch)
    xs = list(range(0, max(1, wp - patch + 1), stride))
    if xs[-1] + patch < wp:
        xs.append(wp - patch)

    if mask_hw is None:
        coords = [(y, x) for y in ys for x in xs]
    else:
        m_pad = np.pad(mask_hw.astype(bool), ((pad, pad), (pad, pad)), mode="constant", constant_values=False)
        # Central [16:112, 16:112] is the ONLY non-zero support of the Hann-96 window
        coords = [(y, x) for y in ys for x in xs if m_pad[y + 16 : y + 112, x + 16 : x + 112].any()]
    return hp, wp, coords


def _make_hann96_win2d(device: torch.device) -> torch.Tensor:
    """Central 96x96 Hann window (non-zero support of `infer_seamless_mad_128`'s 128x128 window)."""
    w96 = np.hanning(96).astype(np.float32) + 1e-3
    return torch.from_numpy(np.outer(w96, w96)).to(device)


def _pad_edge_hw16_gpu(ct_16hw: np.ndarray | torch.Tensor, pad: int, device: torch.device, z_flip: bool) -> torch.Tensor:
    """Move uint8 (16, H, W) volume to GPU once, edge-pad to (hp, wp, 16) for coalesced 16-byte gathers."""
    if isinstance(ct_16hw, np.ndarray):
        arr = np.ascontiguousarray(ct_16hw)
        t = torch.from_numpy(arr).to(device=device, non_blocking=True)
    else:
        t = ct_16hw.to(device=device, non_blocking=True)
    if z_flip:
        t = t.flip(0)
    _, h, w = t.shape
    ry = torch.arange(-pad, h + pad, device=device).clamp_(0, h - 1)
    rx = torch.arange(-pad, w + pad, device=device).clamp_(0, w - 1)
    # Permute to (H, W, 16) before indexing so each pixel is a contiguous 16-byte vector
    t_hw16 = t.permute(1, 2, 0).contiguous()
    return t_hw16[ry][:, rx].contiguous()


def _forward_tta_batch(
    model: nn.Module,
    x_in: torch.Tensor,
    tta: int,
    target_fwd_bs: int,
    use_bf16: bool,
    channels_last: bool,
    static_batch_pad: bool,
) -> torch.Tensor:
    """Run batched TTA forward pass and return averaged (N, 128, 128) float32 logits."""
    n = x_in.shape[0]
    dev = x_in.device
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and dev.type == "cuda") else nullcontext()

    if tta == 1:
        x_cat = x_in
    else:
        x_cat = torch.cat([x_in if k == 0 else x_in.rot90(k, (-2, -1)) for k in range(tta)], dim=0)

    cur_bs = x_cat.shape[0]
    pad_n = (target_fwd_bs - cur_bs) if (static_batch_pad and cur_bs < target_fwd_bs) else 0
    if pad_n > 0:
        x_run = torch.cat((x_cat, torch.zeros((pad_n, *x_cat.shape[1:]), device=dev, dtype=x_cat.dtype)), dim=0)
    else:
        x_run = x_cat

    if channels_last and x_run.ndim == 5:
        x_run = x_run.contiguous(memory_format=torch.channels_last_3d)

    with autocast_ctx:
        out = model(x_run)

    if out.ndim == 4 and out.shape[1] == 1:
        out = out[:, 0]
    out = out[:cur_bs].float()

    if tta == 1:
        return out

    out = out.view(tta, n, out.shape[-2], out.shape[-1])
    lg_acc = out[0] / float(tta)
    for k in range(1, tta):
        lg_acc = lg_acc + out[k].rot90(-k, (-2, -1)) / float(tta)
    return lg_acc


@torch.inference_mode()
def infer_seamless_mad_128_fast(
    model: nn.Module,
    ct_16hw: np.ndarray | torch.Tensor,
    stride: int = 32,
    batch_size: int = 128,
    tta: int = 4,
    device: str | torch.device = "cuda",
    *,
    z_flip: bool = False,
    mask_hw: np.ndarray | None = None,
    norm_mode: str = "resunet384",
    use_bf16: bool = True,
    channels_last: bool = True,
    static_batch_pad: bool = False,
) -> np.ndarray:
    """GPU-resident seamless central-96 Hann logit averaging, mathematically identical to `infer_seamless_mad_128`.

    Args:
        model: Segmentation model mapping `(B, 2, 16, 128, 128) -> (B, 128, 128)` logits.
        ct_16hw: `(16, H, W)` uint8 (or float) CT volume on CPU or GPU.
        stride: Sliding window stride (default 32, exact locked eval).
        batch_size: Forward-pass batch size INCLUDING TTA orientations (e.g. `batch_size=128, tta=4`
            processes 32 spatial tiles x 4 rotations = 128 crops per forward pass).
        tta: Number of 90-degree rotations in `{1, 2, 3, 4}`.
        device: Target device (`"cuda"` or `"cpu"`).
        z_flip: If True, reverse the 16 depth planes on GPU (zero CPU copy for reversed-depth null).
        mask_hw: Optional `(H, W)` bool mask; when provided, skips patches whose central `[16:112, 16:112]`
            has zero True pixels (bit-exact on all True pixels, 2x faster on locked eval).
        norm_mode: `"resunet384"` (exact match to `infer_seamless_mad_128`) or `"transductive"`.
        use_bf16: Enable `bf16` autocast on CUDA.
        channels_last: Use `channels_last_3d` (NDHWC) input layout for Conv3d Tensor Core efficiency.
        static_batch_pad: Pad tail batch to `target_fwd_bs` so `torch.compile` never recompiles.

    Returns:
        `(H, W)` float32 numpy array of seamlessly averaged logits.
    """
    model.eval()
    dev = torch.device(device)
    _, h, w = ct_16hw.shape
    pad = 32
    hp, wp, coords = compute_grid_coords(h, w, stride=stride, pad=pad, patch=128, mask_hw=mask_hw)
    if not coords:
        return np.zeros((h, w), dtype=np.float32)

    norm_fn = _get_norm_fn(norm_mode)
    ct_pad_hw16 = _pad_edge_hw16_gpu(ct_16hw, pad=pad, device=dev, z_flip=z_flip)
    ct_flat = ct_pad_hw16.reshape(-1, 16)

    win96 = _make_hann96_win2d(dev)  # (96, 96)
    acc = torch.zeros(hp * wp, device=dev, dtype=torch.float32)
    wgt = torch.zeros(hp * wp, device=dev, dtype=torch.float32)

    oy = torch.arange(128, device=dev, dtype=torch.long)
    ox = torch.arange(128, device=dev, dtype=torch.long)
    coords_t = torch.tensor(coords, device=dev, dtype=torch.long)  # (N, 2)

    tile_bs = max(1, batch_size // max(1, tta))
    target_fwd_bs = tile_bs * tta
    use_cl = bool(channels_last and dev.type == "cuda")

    n_coords = len(coords)
    for i in range(0, n_coords, tile_bs):
        c_b = coords_t[i : i + tile_bs]
        nb = c_b.shape[0]
        by = c_b[:, 0]
        bx = c_b[:, 1]

        # Vectorized GPU patch gather: (nb, 128, 128) flat spatial indices
        idx = (by[:, None, None] + oy[None, :, None]) * wp + (bx[:, None, None] + ox[None, None, :])
        raw = ct_flat[idx].permute(0, 3, 1, 2)  # (nb, 16, 128, 128) uint8 -> float inside norm_fn
        x_in = norm_fn(raw)

        lg_acc = _forward_tta_batch(
            model,
            x_in,
            tta=tta,
            target_fwd_bs=target_fwd_bs,
            use_bf16=use_bf16,
            channels_last=use_cl,
            static_batch_pad=static_batch_pad,
        )

        # Exact central-96 vectorized accumulation (outer 16px border has win == 0.0)
        idx_c = idx[:, 16:112, 16:112].reshape(-1)
        lg_c = (lg_acc[:, 16:112, 16:112] * win96).reshape(-1)
        w_c = win96.unsqueeze(0).expand(nb, -1, -1).reshape(-1)
        acc.index_add_(0, idx_c, lg_c)
        wgt.index_add_(0, idx_c, w_c)

    out_2d = (acc / wgt.clamp_min(1e-6)).view(hp, wp)[pad : pad + h, pad : pad + w]
    return out_2d.cpu().numpy()


@torch.inference_mode()
def infer_seamless_mad_128_batch(
    model: nn.Module,
    cts_16hw: list[np.ndarray] | np.ndarray,
    stride: int = 32,
    batch_size: int = 128,
    tta: int = 4,
    device: str | torch.device = "cuda",
    *,
    z_flip: bool = False,
    masks_hw: list[np.ndarray] | np.ndarray | None = None,
    chunk_tiles: int = 48,
    norm_mode: str = "resunet384",
    use_bf16: bool = True,
    channels_last: bool = True,
    static_batch_pad: bool = False,
) -> np.ndarray:
    """Multi-tile batched GPU inference for uniform-shape tile stacks (e.g., 48 x 512x512 PHerc0841).

    Streams coordinates across `chunk_tiles` simultaneously so the GPU runs full fixed-size
    batches with zero per-tile tail-batch stalls and a single CPU transfer per chunk.
    """
    model.eval()
    dev = torch.device(device)
    n_total = len(cts_16hw)
    if n_total == 0:
        return np.zeros((0, 0, 0), dtype=np.float32)

    _, h, w = cts_16hw[0].shape
    pad = 32
    hp, wp = h + 2 * pad, w + 2 * pad
    norm_fn = _get_norm_fn(norm_mode)
    win96 = _make_hann96_win2d(dev)
    oy = torch.arange(128, device=dev, dtype=torch.long)
    ox = torch.arange(128, device=dev, dtype=torch.long)
    ry = torch.arange(-pad, h + pad, device=dev).clamp_(0, h - 1)
    rx = torch.arange(-pad, w + pad, device=dev).clamp_(0, w - 1)

    tile_bs = max(1, batch_size // max(1, tta))
    target_fwd_bs = tile_bs * tta
    use_cl = bool(channels_last and dev.type == "cuda")

    results = np.empty((n_total, h, w), dtype=np.float32)

    for t0 in range(0, n_total, chunk_tiles):
        t1 = min(n_total, t0 + chunk_tiles)
        m_cnt = t1 - t0

        # Stack chunk uint8 on GPU once and edge-pad to (m_cnt, hp, wp, 16)
        chunk_np = np.stack([np.ascontiguousarray(cts_16hw[k]) for k in range(t0, t1)], axis=0)
        ct_gpu = torch.from_numpy(chunk_np).to(device=dev, non_blocking=True)
        if z_flip:
            ct_gpu = ct_gpu.flip(1)
        ct_hw16 = ct_gpu.permute(0, 2, 3, 1).contiguous()[:, ry][:, :, rx].contiguous()
        ct_flat = ct_hw16.reshape(-1, 16)  # (m_cnt * hp * wp, 16)

        # Gather all (local_tile_id, y, x) coordinates across this chunk
        all_triplets: list[tuple[int, int, int]] = []
        for local_i in range(m_cnt):
            msk = None if masks_hw is None else masks_hw[t0 + local_i]
            _, _, coords = compute_grid_coords(h, w, stride=stride, pad=pad, patch=128, mask_hw=msk)
            for y, x in coords:
                all_triplets.append((local_i, y, x))

        acc = torch.zeros(m_cnt * hp * wp, device=dev, dtype=torch.float32)
        wgt = torch.zeros(m_cnt * hp * wp, device=dev, dtype=torch.float32)

        if all_triplets:
            trip_t = torch.tensor(all_triplets, device=dev, dtype=torch.long)
            plane_stride = hp * wp
            for i in range(0, len(all_triplets), tile_bs):
                tb = trip_t[i : i + tile_bs]
                nb = tb.shape[0]
                bt = tb[:, 0]
                by = tb[:, 1]
                bx = tb[:, 2]

                idx = (
                    bt[:, None, None] * plane_stride
                    + (by[:, None, None] + oy[None, :, None]) * wp
                    + (bx[:, None, None] + ox[None, None, :])
                )
                raw = ct_flat[idx].permute(0, 3, 1, 2)
                x_in = norm_fn(raw)
                lg_acc = _forward_tta_batch(
                    model,
                    x_in,
                    tta=tta,
                    target_fwd_bs=target_fwd_bs,
                    use_bf16=use_bf16,
                    channels_last=use_cl,
                    static_batch_pad=static_batch_pad,
                )

                idx_c = idx[:, 16:112, 16:112].reshape(-1)
                lg_c = (lg_acc[:, 16:112, 16:112] * win96).reshape(-1)
                w_c = win96.unsqueeze(0).expand(nb, -1, -1).reshape(-1)
                acc.index_add_(0, idx_c, lg_c)
                wgt.index_add_(0, idx_c, w_c)

        out_chunk = (acc / wgt.clamp_min(1e-6)).view(m_cnt, hp, wp)[:, pad : pad + h, pad : pad + w]
        results[t0:t1] = out_chunk.cpu().numpy()

    return results


# ---------------------------------------------------------------------------
# 3. Flexible model loader & compiler (ResUNetHybridSeg / Deep / Looped)
# ---------------------------------------------------------------------------

_ARCH_CLASS_NAMES = {
    "seg": "ResUNetHybridSeg",
    "deep": "ResUNetHybridDeep",
    "looped": "ResUNetHybridLooped",
}


def _discover_arch_class(class_name: str, arch_module: str | None = None):
    """Locate `ResUNetHybridSeg`, `ResUNetHybridDeep`, or `ResUNetHybridLooped` dynamically."""
    candidate_modules = []
    if arch_module:
        candidate_modules.append(arch_module)
    candidate_modules.extend(["resunet_hybrid_arch", "resunet_pretrain_and_scale"])

    for mod_name in candidate_modules:
        try:
            if mod_name.endswith(".py") and Path(mod_name).exists():
                spec = importlib.util.spec_from_file_location("custom_hybrid_arch", mod_name)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            else:
                mod = importlib.import_module(mod_name)
            if hasattr(mod, class_name):
                return getattr(mod, class_name)
        except Exception:
            continue

    # Fallback scan of code/foundation/*.py for newly added architecture files
    fdir = ROOT / "code/foundation"
    if fdir.exists():
        needle = f"class {class_name}("
        for pyf in sorted(fdir.glob("*.py")):
            try:
                txt = pyf.read_text(errors="ignore")
            except OSError:
                continue
            if needle in txt:
                spec = importlib.util.spec_from_file_location(pyf.stem, str(pyf))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, class_name):
                    return getattr(mod, class_name)

    raise ImportError(
        f"Could not locate class {class_name!r} in resunet_hybrid_arch or code/foundation/*.py. "
        f"Pass --arch-module <module_or_path.py> if it lives elsewhere."
    )


def _extract_state_dict_and_meta(raw_obj: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Normalize raw state_dict or wrapped checkpoint dicts and strip `_orig_mod.` compile prefixes."""
    meta: dict[str, Any] = {}
    if isinstance(raw_obj, dict):
        for k in ("arch", "arch_name", "model_class", "arch_kwargs", "model_kwargs", "config"):
            if k in raw_obj:
                meta[k] = raw_obj[k]
        for sd_key in ("ema_state_dict", "ema", "model_state_dict", "model", "state_dict"):
            if sd_key in raw_obj and isinstance(raw_obj[sd_key], dict):
                sd = raw_obj[sd_key]
                break
        else:
            sd = raw_obj
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(raw_obj)}")

    cleaned = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k
        cleaned[nk] = v
    return cleaned, meta


def _infer_seg_kwargs_from_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Infer `(ch, bot_w, use_attn, attn_layers, heads)` from a ResUNetHybrid state_dict."""
    kwargs: dict[str, Any] = {}
    if "encoder.e0.0.weight" in sd and "encoder.e1.0.weight" in sd and "encoder.e2.0.weight" in sd and "encoder.e3.0.weight" in sd:
        c0 = int(sd["encoder.e0.0.weight"].shape[0])
        c1 = int(sd["encoder.e1.0.weight"].shape[0])
        c2 = int(sd["encoder.e2.0.weight"].shape[0])
        c3 = int(sd["encoder.e3.0.weight"].shape[0])
        kwargs["ch"] = (c0, c1, c2, c3)
    if "encoder.bot_p.0.weight" in sd:
        kwargs["bot_w"] = int(sd["encoder.bot_p.0.weight"].shape[0])
    attn_indices = sorted({
        int(k.split(".")[2])
        for k in sd
        if k.startswith("encoder.bot_blocks.") and len(k.split(".")) > 2 and k.split(".")[2].isdigit()
    })
    if attn_indices:
        kwargs["use_attn"] = True
        kwargs["attn_layers"] = len(attn_indices)
        # Infer heads if rope.inv_freq is present or default 8
        qkv_key = f"encoder.bot_blocks.{attn_indices[0]}.qkv.weight"
        if qkv_key in sd and "bot_w" in kwargs:
            bot_w = kwargs["bot_w"]
            kwargs["heads"] = 8 if (bot_w % 32 == 0) else max(1, bot_w // 40)
    elif any(k.startswith("encoder.bot_conv.") for k in sd):
        kwargs["use_attn"] = False
    return kwargs


def _infer_arch_from_state_dict(sd: dict[str, torch.Tensor], meta: dict[str, Any]) -> str:
    """Auto-detect whether a checkpoint is `seg`, `deep`, or `looped`."""
    for mk in ("arch", "arch_name", "model_class"):
        if mk in meta and isinstance(meta[mk], str):
            val = meta[mk].lower()
            if "loop" in val:
                return "looped"
            if "deep" in val:
                return "deep"
            if "seg" in val:
                return "seg"

    keys_joined = " ".join(sd.keys())
    if any(tok in keys_joined for tok in ("loop_step", "step_emb", "loop_gate", "iter_emb", "recur")):
        return "looped"
    if any(tok in keys_joined for tok in ("encoder.e4.", "decoder.d3.", "deep_sup", "ds_head", "aux_head")):
        return "deep"
    return "seg"


def load_hybrid_model(
    ckpt_path: str | Path,
    arch: str = "auto",
    arch_module: str | None = None,
    arch_kwargs: dict[str, Any] | None = None,
    device: str | torch.device = "cuda",
) -> tuple[nn.Module, str, dict[str, Any]]:
    """Load any ResUNetHybridSeg / ResUNetHybridDeep / ResUNetHybridLooped checkpoint cleanly."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd, meta = _extract_state_dict_and_meta(raw)

    resolved_arch = _infer_arch_from_state_dict(sd, meta) if arch == "auto" else arch.lower()
    class_name = _ARCH_CLASS_NAMES.get(resolved_arch, arch)
    cls = _discover_arch_class(class_name, arch_module=arch_module)

    # Merge inferred kwargs -> checkpoint meta kwargs -> user overrides, filtered to cls.__init__ signature
    inferred = _infer_seg_kwargs_from_state_dict(sd)
    merged = dict(inferred)
    for mk in ("arch_kwargs", "model_kwargs"):
        if mk in meta and isinstance(meta[mk], dict):
            merged.update(meta[mk])
    if arch_kwargs:
        merged.update(arch_kwargs)

    sig = inspect.signature(cls.__init__)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not accepts_varkw:
        merged = {k: v for k, v in merged.items() if k in sig.parameters}

    model = cls(**merged)
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model, class_name, merged


def _apply_channels_last_mixed(model: nn.Module) -> nn.Module:
    """Safely convert 5D Conv3d weights to channels_last_3d and 4D Conv2d weights to channels_last."""
    for mod in model.modules():
        if isinstance(mod, nn.Conv3d):
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last_3d)
        elif isinstance(mod, nn.Conv2d):
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last)
    return model


def prepare_model_for_fast_eval(
    model: nn.Module,
    device: str | torch.device = "cuda",
    compile_model: bool = True,
    compile_mode: str = "default",
    channels_last: bool = True,
) -> nn.Module:
    """Configure cuDNN/TF32, optional mixed channels_last_3d/channels_last weights, and optional torch.compile."""
    dev = torch.device(device)
    model.eval()
    if channels_last:
        _apply_channels_last_mixed(model)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        if compile_model:
            model = torch.compile(model, mode=compile_mode)
    return model


def default_batch_size_for_device(device: str | torch.device) -> int:
    """Pick safe high-throughput forward batch size (128 on >=16GB VRAM like GB10, 64 on 8GB 4060)."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 16
    total_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    return 128 if total_gb >= 15.0 else 64


# ---------------------------------------------------------------------------
# 4. Locked Evaluation Runner (exact schema match to h1_transductive_ssl.py)
# ---------------------------------------------------------------------------

def _to_prob(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    if np.nanmin(a) < -1e-3 or np.nanmax(a) > 1.0 + 1e-3:
        return 1.0 / (1.0 + np.exp(-np.clip(a, -15.0, 15.0)))
    return a


def _load_eval_datasets(eval_pack: str | Path | None = None):
    """Load exact locked eval datasets (either from repo disk or a pre-packed remote dir for mcr.local)."""
    if eval_pack is not None:
        ep = Path(eval_pack)
        cts_841 = np.load(ep / "p841_cts.npy", mmap_mode="r")
        msks_841 = np.load(ep / "p841_masks.npy", mmap_mode="r")
        eval_841 = [{"ct": cts_841[i], "mask": msks_841[i]} for i in range(len(cts_841))]
        eval_1447 = []
        for wn in ("w058", "w060"):
            z = np.load(ep / f"{wn}.npz")
            eval_1447.append({
                "name": f"PHerc1447_{wn}",
                "w": wn,
                "ct": z["ct"],
                "ink": z["ink"].astype(bool),
                "mask": z["mask"].astype(bool),
            })
        return eval_841, eval_1447

    from locked_eval import load_pherc1447_locked
    from wide_dense_adapt import load_supervised_studio_tiles

    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_locked("w058"), load_pherc1447_locked("w060")]
    return eval_841, eval_1447


@torch.inference_mode()
def evaluate_ckpt_locked_fast(
    ckpt_path: str | Path,
    tag: str,
    out_dir: str | Path,
    *,
    arch: str = "auto",
    arch_module: str | None = None,
    arch_kwargs: dict[str, Any] | None = None,
    stride: int = 32,
    rev_stride: int = 32,
    tta: int = 4,
    rev_tta: int = 1,
    batch_size: int | None = None,
    compile_model: bool = True,
    compile_mode: str = "default",
    channels_last: bool = True,
    norm_mode: str = "resunet384",
    mask_only: bool = False,
    overwrite_maps: bool = False,
    eval_pack: str | Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Fast GPU-resident locked evaluation with exact schema compatibility to `evaluate_ckpt_locked`."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from bootstrap_ci import bootstrap_ap_ci_2d, paired_bootstrap_delta_2d, paired_bootstrap_delta_841
    from locked_eval import load_stored_1447_map
    from repro_seamless_eval import seam_ratio

    t_start = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    bs = batch_size if batch_size is not None else default_batch_size_for_device(dev)

    model, class_name, model_kwargs = load_hybrid_model(
        ckpt_path, arch=arch, arch_module=arch_module, arch_kwargs=arch_kwargs, device=dev
    )
    model_run = prepare_model_for_fast_eval(
        model, device=dev, compile_model=compile_model, compile_mode=compile_mode, channels_last=channels_last
    )
    print(
        f"=== Fast Locked Eval [{tag}] | {class_name}({model_kwargs}) | "
        f"stride={stride} rev_stride={rev_stride} tta={tta} bs={bs} compile={compile_model} "
        f"cl3d={channels_last} norm={norm_mode} mask_only={mask_only} ===",
        flush=True,
    )

    eval_841, eval_1447 = _load_eval_datasets(eval_pack=eval_pack)
    map_fp = out_dir / f"maps_{tag}.npz"

    t_infer0 = time.monotonic()
    total_fwd_crops = 0
    if map_fp.exists() and not overwrite_maps:
        print(f"  Reusing cached maps: {map_fp}", flush=True)
        z = np.load(map_fp)
        p841_f, p841_r = z["p841_f"], z["p841_r"]
        w58_f, w58_r = z["w058_f"], z["w058_r"]
        w60_f, w60_r = z["w060_f"], z["w060_r"]
    else:
        use_static_pad = bool(compile_model and dev.type == "cuda")
        chunk_tiles = 48 if (dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 15 * 1024**3) else 16

        # 1) PHerc0841 (48 tiles, batched across tiles)
        t8 = time.monotonic()
        cts_841 = [it["ct"] for it in eval_841]
        msks_841 = [(it["mask"] > 0) for it in eval_841] if mask_only else None
        p841_f = infer_seamless_mad_128_batch(
            model_run, cts_841, stride=stride, batch_size=bs, tta=tta, device=dev,
            z_flip=False, masks_hw=msks_841, chunk_tiles=chunk_tiles, norm_mode=norm_mode,
            channels_last=channels_last, static_batch_pad=use_static_pad,
        )
        p841_r = infer_seamless_mad_128_batch(
            model_run, cts_841, stride=rev_stride, batch_size=bs, tta=rev_tta, device=dev,
            z_flip=True, masks_hw=msks_841, chunk_tiles=chunk_tiles, norm_mode=norm_mode,
            channels_last=channels_last, static_batch_pad=use_static_pad,
        )
        n8_f = sum(len(compute_grid_coords(512, 512, stride, mask_hw=(None if msks_841 is None else msks_841[i]))[2]) for i in range(len(cts_841)))
        n8_r = sum(len(compute_grid_coords(512, 512, rev_stride, mask_hw=(None if msks_841 is None else msks_841[i]))[2]) for i in range(len(cts_841)))
        total_fwd_crops += n8_f * tta + n8_r * rev_tta
        print(f"  [eval {tag}] PHerc0841 (48 tiles) done in {time.monotonic() - t8:.1f}s ({n8_f*tta + n8_r*rev_tta:,} crops)", flush=True)

        # 2) PHerc1447 w058 & w060
        maps_1447_res = {}
        for w in eval_1447:
            tw = time.monotonic()
            m_use = w["mask"] if mask_only else None
            mf = infer_seamless_mad_128_fast(
                model_run, w["ct"], stride=stride, batch_size=bs, tta=tta, device=dev,
                z_flip=False, mask_hw=m_use, norm_mode=norm_mode,
                channels_last=channels_last, static_batch_pad=use_static_pad,
            )
            mr = infer_seamless_mad_128_fast(
                model_run, w["ct"], stride=rev_stride, batch_size=bs, tta=rev_tta, device=dev,
                z_flip=True, mask_hw=m_use, norm_mode=norm_mode,
                channels_last=channels_last, static_batch_pad=use_static_pad,
            )
            nf = len(compute_grid_coords(w["ct"].shape[1], w["ct"].shape[2], stride, mask_hw=m_use)[2])
            nr = len(compute_grid_coords(w["ct"].shape[1], w["ct"].shape[2], rev_stride, mask_hw=m_use)[2])
            total_fwd_crops += nf * tta + nr * rev_tta
            maps_1447_res[w["w"]] = (mf, mr)
            print(f"  [eval {tag}] {w['name']} done in {time.monotonic() - tw:.1f}s ({nf*tta + nr*rev_tta:,} crops)", flush=True)

        w58_f, w58_r = maps_1447_res["w058"]
        w60_f, w60_r = maps_1447_res["w060"]
        np.savez_compressed(
            map_fp,
            p841_f=p841_f.astype(np.float16), p841_r=p841_r.astype(np.float16),
            w058_f=w58_f.astype(np.float16), w058_r=w58_r.astype(np.float16),
            w060_f=w60_f.astype(np.float16), w060_r=w60_r.astype(np.float16),
        )
    infer_sec = time.monotonic() - t_infer0

    p841_fp, p841_rp = _to_prob(p841_f), _to_prob(p841_r)
    w58_fp, w58_rp = _to_prob(w58_f), _to_prob(w58_r)
    w60_fp, w60_rp = _to_prob(w60_f), _to_prob(w60_r)

    pf, pr, yt = [], [], []
    for i, it in enumerate(eval_841):
        m = it["mask"] > 0
        pf.append(p841_fp[i][m]); pr.append(p841_rp[i][m]); yt.append(it["mask"][m] == 2)
    pf, pr, yt = np.concatenate(pf), np.concatenate(pr), np.concatenate(yt)

    res: dict[str, Any] = {
        "tag": tag,
        "arch": class_name,
        "eval_config": {
            "stride": stride, "rev_stride": rev_stride, "tta": tta, "rev_tta": rev_tta,
            "batch_size": bs, "compile": compile_model, "channels_last": channels_last,
            "norm_mode": norm_mode, "mask_only": mask_only,
        },
        "PHerc0841": {
            "ap": float(average_precision_score(yt, pf)),
            "auc": float(roc_auc_score(yt, pf)),
            "rev_auc": float(roc_auc_score(yt, pr)),
        },
    }
    for w, mf, mr in ((eval_1447[0], w58_fp, w58_rp), (eval_1447[1], w60_fp, w60_rp)):
        m = w["mask"] & np.isfinite(mf)
        ci = bootstrap_ap_ci_2d(mf, w["ink"], w["mask"])
        res[w["name"]] = {
            "ap": float(average_precision_score(w["ink"][m], mf[m])),
            "auc": float(roc_auc_score(w["ink"][m], mf[m])),
            "rev_auc": float(roc_auc_score(w["ink"][m], mr[m])),
            "seam_ratio": float(seam_ratio(mf)) if not mask_only else None,
            "bare_mean_prob": float(mf[m & (~w["ink"])].mean()),
            "ci95": ci["ci95"],
        }
    res["macro_ap"] = float(np.mean([res["PHerc0841"]["ap"], res["PHerc1447_w058"]["ap"], res["PHerc1447_w060"]["ap"]]))
    res["macro_auc"] = float(np.mean([res["PHerc0841"]["auc"], res["PHerc1447_w058"]["auc"], res["PHerc1447_w060"]["auc"]]))

    ref_fp = ROOT / "outputs/foundation/h1_surface_ssl_gate/maps_scratch_eq_s0.npz"
    if ref_fp.exists():
        rz = np.load(ref_fp)
        res["paired_vs_scratch_eq_s0"] = {
            "PHerc0841": paired_bootstrap_delta_841(p841_fp, _to_prob(rz["p841_fwd"]), eval_841),
            "PHerc1447_w058": paired_bootstrap_delta_2d(w58_fp, _to_prob(rz["w058_fwd"]), eval_1447[0]["ink"], eval_1447[0]["mask"]),
            "PHerc1447_w060": paired_bootstrap_delta_2d(w60_fp, _to_prob(rz["w060_fwd"]), eval_1447[1]["ink"], eval_1447[1]["mask"]),
        }

    if eval_pack is None:
        ens_arg = {}
        for w, mf in ((eval_1447[0], w58_fp), (eval_1447[1], w60_fp)):
            arg = load_stored_1447_map(w, "argus256tta")
            if arg is not None:
                blend = 0.8 * arg + 0.2 * mf
                ens_arg[w["name"]] = paired_bootstrap_delta_2d(blend, arg, w["ink"], w["mask"])
        res["ensemble_80_20_vs_argus256tta"] = ens_arg

    total_sec = time.monotonic() - t_start
    res["timing"] = {
        "infer_sec": round(infer_sec, 2),
        "total_sec": round(total_sec, 2),
        "total_fwd_crops": int(total_fwd_crops),
        "crops_per_sec": round(total_fwd_crops / max(infer_sec, 1e-6), 1) if total_fwd_crops else None,
    }

    eval_fp = out_dir / f"eval_{tag}.json"
    eval_fp.write_text(json.dumps(res, indent=2))

    r8, r58, r60 = res["PHerc0841"], res["PHerc1447_w058"], res["PHerc1447_w060"]
    print(
        f"  EVAL [{tag:24s}] 841={r8['ap']:.3f}/{r8['auc']:.3f}(r={r8['rev_auc']:.2f}) | "
        f"w058={r58['ap']:.3f}/{r58['auc']:.3f}(r={r58['rev_auc']:.2f}, bare={r58['bare_mean_prob']:.2f}) | "
        f"w060={r60['ap']:.3f}/{r60['auc']:.3f}(r={r60['rev_auc']:.2f}) | "
        f"Macro={res['macro_ap']:.4f}/{res['macro_auc']:.4f} | {total_sec:.1f}s ({res['timing']['crops_per_sec']} crops/s)",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 5. CPU Self-Test Suite (strict mathematical equivalence < 1e-4 vs reference)
# ---------------------------------------------------------------------------

def _reference_infer_seamless_mad_128_cpu(model: nn.Module, ct_16hw: np.ndarray, stride=32, batch_size=8, tta=4) -> np.ndarray:
    """Exact copy of `h1_surface_ssl_gate.infer_seamless_mad_128` runnable on CPU (no CUDA autocast)."""
    from resunet_384_wholeletter import prepare_mad_dz_16

    model.eval()
    _, h, w = ct_16hw.shape
    pad = 32
    ct_pad = np.pad(ct_16hw, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    hp, wp = ct_pad.shape[1], ct_pad.shape[2]
    ys = list(range(0, max(1, hp - 128 + 1), stride))
    if ys[-1] + 128 < hp:
        ys.append(hp - 128)
    xs = list(range(0, max(1, wp - 128 + 1), stride))
    if xs[-1] + 128 < wp:
        xs.append(wp - 128)

    win = np.zeros(128, dtype=np.float32)
    win[16:112] = np.hanning(96).astype(np.float32) + 1e-3
    win2d = torch.from_numpy(np.outer(win, win))
    acc = torch.zeros((hp, wp), dtype=torch.float32)
    wgt = torch.zeros((hp, wp), dtype=torch.float32)

    coords = [(y, x) for y in ys for x in xs]
    with torch.inference_mode():
        for i in range(0, len(coords), batch_size):
            bc = coords[i : i + batch_size]
            arr = np.stack([ct_pad[:, y : y + 128, x : x + 128] for y, x in bc]).astype(np.float32)
            x_in = prepare_mad_dz_16(torch.from_numpy(arr))
            lg_acc = torch.zeros((len(bc), 128, 128), dtype=torch.float32)
            for krot in range(tta):
                xr = x_in.rot90(krot, (-2, -1)) if krot else x_in
                lg = model(xr).float()
                if krot:
                    lg = lg.rot90(-krot, (-2, -1))
                lg_acc += lg / float(tta)
            for (y, x), lg in zip(bc, lg_acc, strict=True):
                acc[y : y + 128, x : x + 128] += lg * win2d
                wgt[y : y + 128, x : x + 128] += win2d

    return (acc / wgt.clamp_min(1e-6))[pad : pad + h, pad : pad + w].numpy()


def run_cpu_unit_tests() -> None:
    """Comprehensive CPU-only verification of exact mathematical equivalence (< 1e-4)."""
    from resunet_384_wholeletter import prepare_mad_dz_16 as ref_prep_384
    from h1_transductive_ssl import prepare_mad_dz_16 as ref_prep_trans
    from resunet_hybrid_arch import ResUNetHybridSeg

    print("=== Running CPU Unit Tests for fast_locked_eval.py ===", flush=True)
    rng = np.random.default_rng(12345)
    torch.manual_seed(12345)

    # Test 1: prepare_mad_dz_16_fast vs ref_prep_384 (uint8, float32, degenerate constant/near-constant)
    raw_u8 = torch.from_numpy(rng.integers(0, 256, size=(6, 16, 128, 128), dtype=np.uint8)).float()
    raw_u8[4] = 42.0  # degenerate constant tile -> triggers std fallback
    raw_u8[5] = torch.from_numpy(rng.normal(120.0, 25.0, size=(16, 128, 128)).astype(np.float32))
    d_prep384 = (prepare_mad_dz_16_fast(raw_u8) - ref_prep_384(raw_u8)).abs().max().item()
    assert d_prep384 < 1e-5, f"prepare_mad_dz_16_fast diff too large: {d_prep384}"
    print(f"  [PASS] prepare_mad_dz_16_fast vs resunet_384_wholeletter: max_diff={d_prep384:.2e}", flush=True)

    # Test 2: prepare_mad_dz_16_transductive_fast vs h1_transductive_ssl.prepare_mad_dz_16
    d_preptr = (prepare_mad_dz_16_transductive_fast(raw_u8) - ref_prep_trans(raw_u8)).abs().max().item()
    assert d_preptr < 1e-5, f"prepare_mad_dz_16_transductive_fast diff too large: {d_preptr}"
    print(f"  [PASS] prepare_mad_dz_16_transductive_fast vs h1_transductive_ssl: max_diff={d_preptr:.2e}", flush=True)

    # Test 3: Tiny deterministic 3D->2D model (fast on CPU) + real ResUNetHybridSeg
    class Tiny3DSeg(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv3d(2, 4, 3, padding=1)
            self.c2 = nn.Conv3d(4, 1, (16, 3, 3), padding=(0, 1, 1))

        def forward(self, x):
            return self.c2(torch.nn.functional.gelu(self.c1(x)))[:, 0, 0]

    tiny = Tiny3DSeg().eval()

    # Non-divisible synthetic volume (exercises irregular trailing edge tiles!)
    ct_syn = rng.integers(0, 256, size=(16, 173, 211), dtype=np.uint8)
    for stride, tta, bs, pad_static in [
        (32, 4, 12, False),
        (32, 4, 16, True),
        (32, 1, 8, True),
        (48, 2, 10, False),
    ]:
        ref = _reference_infer_seamless_mad_128_cpu(tiny, ct_syn, stride=stride, batch_size=4, tta=tta)
        fast = infer_seamless_mad_128_fast(
            tiny, ct_syn, stride=stride, batch_size=bs, tta=tta, device="cpu",
            use_bf16=False, channels_last=False, static_batch_pad=pad_static,
        )
        max_d = float(np.abs(ref - fast).max())
        assert max_d < 1e-4, f"Mismatch (stride={stride}, tta={tta}, bs={bs}): max_diff={max_d}"
        print(f"  [PASS] infer_seamless_mad_128_fast (173x211, stride={stride}, tta={tta}, bs={bs}, pad={pad_static}): max_diff={max_d:.2e}", flush=True)

    # Test 4: z_flip=True on GPU/CPU vs ct[::-1].copy()
    ref_rev = _reference_infer_seamless_mad_128_cpu(tiny, ct_syn[::-1].copy(), stride=32, batch_size=4, tta=1)
    fast_rev = infer_seamless_mad_128_fast(
        tiny, ct_syn, stride=32, batch_size=8, tta=1, device="cpu", z_flip=True, use_bf16=False, channels_last=False,
    )
    d_rev = float(np.abs(ref_rev - fast_rev).max())
    assert d_rev < 1e-4, f"z_flip mismatch: {d_rev}"
    print(f"  [PASS] z_flip=True vs ct[::-1].copy(): max_diff={d_rev:.2e}", flush=True)

    # Test 5: Exact mask_hw filtering (bit-exact on all True pixels while skipping patches!)
    mask_syn = np.zeros((173, 211), dtype=bool)
    mask_syn[20:95, 30:110] = True
    ref_full = _reference_infer_seamless_mad_128_cpu(tiny, ct_syn, stride=32, batch_size=4, tta=4)
    fast_msk = infer_seamless_mad_128_fast(
        tiny, ct_syn, stride=32, batch_size=12, tta=4, device="cpu", mask_hw=mask_syn, use_bf16=False, channels_last=False,
    )
    _, _, c_all = compute_grid_coords(173, 211, stride=32)
    _, _, c_msk = compute_grid_coords(173, 211, stride=32, mask_hw=mask_syn)
    d_msk = float(np.abs(ref_full[mask_syn] - fast_msk[mask_syn]).max())
    assert len(c_msk) < len(c_all), "Expected mask_hw to skip patches"
    assert d_msk < 1e-4, f"mask_hw mismatch: {d_msk}"
    print(f"  [PASS] mask_hw exact filter ({len(c_msk)}/{len(c_all)} patches): max_diff_on_mask={d_msk:.2e}", flush=True)

    # Test 6: Multi-tile batch inference vs individual reference calls
    tiles = [rng.integers(0, 256, size=(16, 160, 160), dtype=np.uint8) for _ in range(3)]
    ref_b = np.stack([_reference_infer_seamless_mad_128_cpu(tiny, t, stride=32, batch_size=4, tta=4) for t in tiles])
    fast_b = infer_seamless_mad_128_batch(
        tiny, tiles, stride=32, batch_size=16, tta=4, device="cpu", chunk_tiles=2,
        use_bf16=False, channels_last=False, static_batch_pad=True,
    )
    d_batch = float(np.abs(ref_b - fast_b).max())
    assert d_batch < 1e-4, f"Batch inference mismatch: {d_batch}"
    print(f"  [PASS] infer_seamless_mad_128_batch (3 tiles, chunk=2, static_pad=True): max_diff={d_batch:.2e}", flush=True)

    # Test 7: Real ResUNetHybridSeg (11.2M) + mixed channels_last_3d/channels_last on a 128x128 crop
    seg = ResUNetHybridSeg(ch=(24, 48, 96, 192), bot_w=320, use_attn=True).eval()
    ct_128 = rng.integers(0, 256, size=(16, 128, 128), dtype=np.uint8)
    ref_seg = _reference_infer_seamless_mad_128_cpu(seg, ct_128, stride=64, batch_size=4, tta=4)
    fast_seg = infer_seamless_mad_128_fast(
        seg, ct_128, stride=64, batch_size=16, tta=4, device="cpu", use_bf16=False, channels_last=False,
    )
    d_seg = float(np.abs(ref_seg - fast_seg).max())
    assert d_seg < 1e-4, f"Real ResUNetHybridSeg mismatch: {d_seg}"
    print(f"  [PASS] Real ResUNetHybridSeg (11.2M, stride=64, tta=4): max_diff={d_seg:.2e}", flush=True)

    seg_cl = ResUNetHybridSeg(ch=(24, 48, 96, 192), bot_w=320, use_attn=True).eval()
    seg_cl.load_state_dict(seg.state_dict())
    _apply_channels_last_mixed(seg_cl)
    x_cl = torch.randn(2, 2, 16, 128, 128)
    with torch.inference_mode():
        d_cl = float((seg(x_cl) - seg_cl(x_cl.contiguous(memory_format=torch.channels_last_3d))).abs().max().item())
    assert d_cl < 1e-4, f"channels_last_3d mismatch: {d_cl}"
    print(f"  [PASS] Mixed channels_last_3d/channels_last on ResUNetHybridSeg: max_diff={d_cl:.2e}", flush=True)

    # Test 8: Checkpoint auto-loader (including _orig_mod. stripping and real checkpoint if on disk)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ck_compiled = Path(td) / "compiled_seg.pt"
        torch.save({f"_orig_mod.{k}": v for k, v in seg.state_dict().items()}, ck_compiled)
        m_ld, cname, mkw = load_hybrid_model(ck_compiled, arch="auto", device="cpu")
        assert cname == "ResUNetHybridSeg" and mkw["ch"] == (24, 48, 96, 192) and mkw["bot_w"] == 320
        print(f"  [PASS] load_hybrid_model auto-infer + _orig_mod strip -> {cname}({mkw})", flush=True)

    real_ck = ROOT / "outputs/foundation/h1_transductive_ssl/trans_ssl3k_then_sft_s0_ema.pt"
    if real_ck.exists():
        _, cname_r, mkw_r = load_hybrid_model(real_ck, arch="auto", device="cpu")
        assert cname_r == "ResUNetHybridSeg"
        print(f"  [PASS] load_hybrid_model on real checkpoint {real_ck.name} -> {cname_r}({mkw_r})", flush=True)

    print("=== ALL CPU UNIT TESTS PASSED (< 1e-4 exact equivalence) ===", flush=True)


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Fast GPU-resident locked evaluation for ResUNetHybridSeg / Deep / Looped checkpoints."
    )
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only mathematical equivalence unit tests and exit.")
    ap.add_argument("--ckpt", default=None, help="Path to model checkpoint (.pt).")
    ap.add_argument("--tag", default=None, help="Tag for output maps_{tag}.npz and eval_{tag}.json.")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/foundation/h1_transductive_ssl"), help="Output directory.")
    ap.add_argument("--arch", default="auto", choices=["auto", "seg", "deep", "looped"], help="Model architecture.")
    ap.add_argument("--arch-module", default=None, help="Optional Python module or file path defining the model class.")
    ap.add_argument("--arch-kwargs", default=None, help="Optional JSON dict of extra constructor kwargs.")
    ap.add_argument("--stride", type=int, default=32, help="Forward pass sliding-window stride (32 = exact locked eval).")
    ap.add_argument("--rev-stride", type=int, default=32, help="Reversed-depth null pass stride (32 = exact locked eval).")
    ap.add_argument("--tta", type=int, default=4, choices=[1, 2, 3, 4], help="Forward pass rotation TTA (4 = exact locked eval).")
    ap.add_argument("--rev-tta", type=int, default=1, choices=[1, 2, 3, 4], help="Reversed-depth TTA (1 = exact locked eval).")
    ap.add_argument("--batch-size", type=int, default=None, help="Forward batch size incl. TTA (auto: 128 on >=16GB, 64 on 8GB).")
    ap.add_argument("--norm-mode", default="resunet384", choices=["resunet384", "transductive"], help="Normalization mode.")
    ap.add_argument("--mask-only", action="store_true", help="Skip patches with zero labeled pixels in central-96 (2x faster, bit-exact on locked metrics).")
    ap.add_argument("--compile", dest="compile_model", action="store_true", default=True, help="Enable torch.compile (default).")
    ap.add_argument("--no-compile", dest="compile_model", action="store_false", help="Disable torch.compile.")
    ap.add_argument("--compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"])
    ap.add_argument("--channels-last", dest="channels_last", action="store_true", default=True, help="Enable channels_last_3d (default).")
    ap.add_argument("--no-channels-last", dest="channels_last", action="store_false", help="Disable channels_last_3d.")
    ap.add_argument("--overwrite-maps", action="store_true", help="Recompute maps even if maps_{tag}.npz already exists.")
    ap.add_argument("--eval-pack", default=None, help="Optional pre-packed locked eval directory (for mcr.local remote eval).")
    ap.add_argument("--device", default="cuda", help="Device (cuda or cpu).")
    args = ap.parse_args()

    if args.self_test:
        run_cpu_unit_tests()
        return

    if not args.ckpt or not args.tag:
        ap.error("--ckpt and --tag are required unless --self-test is passed.")

    akw = json.loads(args.arch_kwargs) if args.arch_kwargs else None
    evaluate_ckpt_locked_fast(
        args.ckpt,
        args.tag,
        args.out_dir,
        arch=args.arch,
        arch_module=args.arch_module,
        arch_kwargs=akw,
        stride=args.stride,
        rev_stride=args.rev_stride,
        tta=args.tta,
        rev_tta=args.rev_tta,
        batch_size=args.batch_size,
        compile_model=args.compile_model,
        compile_mode=args.compile_mode,
        channels_last=args.channels_last,
        norm_mode=args.norm_mode,
        mask_only=args.mask_only,
        overwrite_maps=args.overwrite_maps,
        eval_pack=args.eval_pack,
        device=args.device,
    )


if __name__ == "__main__":
    main()
