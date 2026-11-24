"""Phase 2: Upgraded 128x128x16 WideInkSegmenter with z_peak sheet alignment, multiscale FPN decoder & Attention Adapter."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plane_scale_train import write_json
from plane_ssl import ROOT, init
from wide_dense_adapt import (
    load_pherc1447_winding,
    load_supervised_studio_tiles,
    masked_bce_dice,
    prepare_tile_inputs_16,
)
from wide_dense_converge import split_train_val_tiles
from wide_dense_pretrain import OUT, TRAIN_SCROLLS, WideDenseViT

OUT_V2 = ROOT / "outputs/foundation/wide_dense_v2"


def align_stack_to_sheet_peak(ct_16hw, target_plane=7.0, sigma_xy=32.0):
    """Align a (16, H, W) raw CT stack along z so its smooth local sheet-intensity peak sits at target_plane.
    Uses ZERO ink labels — purely raw CT density profile!
    """
    ct_f = ct_16hw.astype(np.float32)
    _, h, w = ct_f.shape
    # Downsample 8x laterally for fast, smooth sheet-peak estimation (~75 um bins)
    ds = 8
    hd, wd = max(2, h // ds), max(2, w // ds)
    small = np.stack([cv2.resize(ct_f[z], (wd, hd), interpolation=cv2.INTER_AREA) for z in range(16)], axis=0)
    # Smooth strongly laterally (sigma_xy/ds) and mildly in depth (sigma=1.0)
    smooth = gaussian_filter(small, sigma=(1.0, max(1.0, sigma_xy / ds), max(1.0, sigma_xy / ds)))
    # Peak of papyrus sheet interior within planes [2..13] (avoids boundary artifacts)
    sub = smooth[2:14]
    idx = np.argmax(sub, axis=0) + 2  # (hd, wd)
    # Parabolic sub-plane refinement
    yy, xx = np.meshgrid(np.arange(hd), np.arange(wd), indexing="ij")
    c0 = smooth[idx, yy, xx]
    cm = smooth[np.clip(idx - 1, 0, 15), yy, xx]
    cp = smooth[np.clip(idx + 1, 0, 15), yy, xx]
    den = 2.0 * (cm - 2.0 * c0 + cp)
    delta = np.where(np.abs(den) > 1e-5, np.clip((cm - cp) / den, -0.5, 0.5), 0.0)
    z_peak_small = (idx + delta).astype(np.float32)
    z_peak = cv2.resize(z_peak_small, (w, h), interpolation=cv2.INTER_LINEAR)
    shift = z_peak - float(target_plane)  # positive shift means peak is deeper -> sample at z + shift

    # Resample each output plane z at source depth (z + shift) with linear interpolation + border clamp
    out = np.empty_like(ct_16hw)
    for z in range(16):
        src = np.clip(z + shift, 0.0, 15.0)
        z0 = np.floor(src).astype(np.int32)
        z1 = np.minimum(z0 + 1, 15)
        frac = src - z0
        v0 = np.take_along_axis(ct_f, z0[None], axis=0)[0]
        v1 = np.take_along_axis(ct_f, z1[None], axis=0)[0]
        out[z] = np.clip(np.rint((1.0 - frac) * v0 + frac * v1), 0, 255).astype(np.uint8)
    return out, float(np.median(z_peak))


def interpolate_pos_embed(pos_16, new_side=32):
    """Bicubic-interpolate (1, 256, W) ViT positional embedding -> (1, new_side^2, W)."""
    _, n, w = pos_16.shape
    old_side = int(round(math.sqrt(n)))
    p2d = pos_16.reshape(1, old_side, old_side, w).permute(0, 3, 1, 2)
    p_new = F.interpolate(p2d, size=(new_side, new_side), mode="bicubic", align_corners=False)
    return p_new.permute(0, 2, 3, 1).reshape(1, new_side * new_side, w)


class ResBlock2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.gelu(self.conv(x) + self.skip(x))


class WideDenseViT128(WideDenseViT):
    """WideDenseViT extended to 128x128x16 (32x32=1024 tokens) returning both fine stem pyramid & transformer tokens."""

    def __init__(self, width=192, depth=6, heads=6):
        super().__init__(width=width, depth=depth, heads=heads)
        self.position = nn.Parameter(torch.zeros(1, 1024, width))
        nn.init.normal_(self.position, std=0.02)

    def load_from_64_ckpt(self, ckpt_path):
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd["position"] = interpolate_pos_embed(sd["position"], new_side=32)
        self.load_state_dict(sd, strict=True)

    def encode_pyramid(self, x):
        # x: (B, 2, 16, 128, 128)
        # Level 2 (64x64, stride 2 from stem3d[:3]): (B, 24, 16, 64, 64)
        h2 = self.stem3d[:3](x)
        # Level 4 (32x32, stride 4 from stem3d[3:]): (B, 32, 8, 32, 32)
        h4 = self.stem3d[3:](h2)
        b, c, d, hh, ww = h4.shape
        proj = self.proj(h4.reshape(b, c * d, hh, ww))  # (B, width, 32, 32)
        tok = proj.flatten(2).transpose(1, 2) + self.position  # (B, 1024, width)
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)
        return h2, tok  # h2: (B, 24, 16, 64, 64), tok: (B, 1024, width)


class WideInkSegmenterV2(nn.Module):
    """128x128x16 Multiscale U-Net/FPN + Attention Adapter on WideDenseViT128."""

    def __init__(self, backbone, mode):
        super().__init__()
        self.backbone = backbone
        self.mode = mode
        w = backbone.width

        if mode == "attn_adapter_fpn":
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.adapter = nn.TransformerEncoderLayer(
                w, 6, w * 3, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
            )
            self.adapter_norm = nn.LayerNorm(w)
        elif mode == "unfreeze_top2_fpn":
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            for blk in self.backbone.blocks[-2:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for p in self.backbone.norm.parameters():
                p.requires_grad_(True)
            self.adapter = None
        elif mode in ("full_finetune_fpn", "scratch_fpn"):
            self.adapter = None
        else:
            raise ValueError(mode)

        # Lightweight full-res (128x128) depth-aware skip stem so fine stroke edges & crackle survive!
        self.fine_s1 = nn.Sequential(
            nn.Conv3d(2, 12, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=1),  # -> (B, 12, 8, 128, 128)
            nn.GroupNorm(4, 12),
            nn.GELU(),
        )
        self.proj_s1 = nn.Sequential(nn.Conv2d(12 * 8, 32, 1), nn.GroupNorm(4, 32), nn.GELU())
        # Compress h2 (24 * 16 = 384 ch at 64x64) -> 48 ch (preserves full 16-plane z order at 2x resolution!)
        self.proj_s2 = nn.Sequential(nn.Conv2d(24 * 16, 48, 1), nn.GroupNorm(6, 48), nn.GELU())

        # Multiscale FPN / U-Net Decoder: 32x32 (192ch) -> 64x64 (+48ch) -> 128x128 (+32ch) -> 1ch logits
        self.dec4 = ResBlock2d(w, 96)
        self.dec2 = ResBlock2d(96 + 48, 64)
        self.dec1 = ResBlock2d(64 + 32, 32)
        self.out_conv = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        # x: (B, 2, 16, 128, 128)
        if self.mode == "attn_adapter_fpn":
            with torch.no_grad():
                h2, tok = self.backbone.encode_pyramid(x)
        else:
            h2, tok = self.backbone.encode_pyramid(x)

        if self.adapter is not None:
            tok = self.adapter_norm(tok + self.adapter(tok))

        f4 = tok.transpose(1, 2).reshape(-1, self.backbone.width, 32, 32)
        s2 = self.proj_s2(h2.reshape(h2.shape[0], -1, 64, 64))
        s1_3d = self.fine_s1(x)
        s1 = self.proj_s1(s1_3d.reshape(s1_3d.shape[0], -1, 128, 128))

        d4 = self.dec4(f4)
        d2 = self.dec2(torch.cat([F.interpolate(d4, size=(64, 64), mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=(128, 128), mode="bilinear", align_corners=False), s1], dim=1))
        return self.out_conv(d1)[:, 0]  # (B, 128, 128)


def sample_dense_batch_128(train_items, batch_size, rng, device):
    """Sample balanced 184x184 -> continuously rotated 128x128x16 crops with +-3 plane depth jitter & scan aug."""
    by_scroll = {}
    for idx, it in enumerate(train_items):
        by_scroll.setdefault(it["scroll"], []).append(idx)
    scroll_names = sorted(by_scroll)

    raw184 = np.empty((batch_size, 16, 184, 184), dtype=np.uint8)
    lab184 = np.empty((batch_size, 1, 184, 184), dtype=np.float32)
    q10s = np.empty((batch_size, 1, 1, 1), dtype=np.float32)
    iqrs = np.empty((batch_size, 1, 1, 1), dtype=np.float32)

    for i in range(batch_size):
        sc = scroll_names[i % len(scroll_names)]
        it = train_items[by_scroll[sc][int(rng.integers(len(by_scroll[sc])))]]
        cy, cx = it["anchors"][int(rng.integers(len(it["anchors"])))]
        cy = int(np.clip(cy + rng.integers(-24, 25), 92, 512 - 92))
        cx = int(np.clip(cx + rng.integers(-24, 25), 92, 512 - 92))
        raw184[i] = it["ct"][:, cy - 92 : cy + 92, cx - 92 : cx + 92]
        lab184[i, 0] = it["mask"][cy - 92 : cy + 92, cx - 92 : cx + 92]
        q10s[i, 0, 0, 0] = it["q10"]
        iqrs[i, 0, 0, 0] = it["iqr"]

    ct_t = torch.from_numpy(raw184).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab184).to(device, dtype=torch.float32)
    q10_t = torch.from_numpy(q10s).to(device)
    iqr_t = torch.from_numpy(iqrs).to(device)

    angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=batch_size), device=device, dtype=torch.float32)
    fh = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
    fv = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
    scale = 128.0 / 184.0
    c = torch.cos(angles) * scale
    s = torch.sin(angles) * scale
    sx = torch.where(fh, -1.0, 1.0)
    sy = torch.where(fv, -1.0, 1.0)
    theta = torch.zeros(batch_size, 2, 3, device=device, dtype=torch.float32)
    theta[:, 0, 0] = c * sx
    theta[:, 0, 1] = -s * sy
    theta[:, 1, 0] = s * sx
    theta[:, 1, 1] = c * sy
    grid = F.affine_grid(theta, (batch_size, 1, 128, 128), align_corners=False)

    ct128 = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    lb128 = F.grid_sample(lb_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()

    # Wider +-3 plane depth jitter (never flips z!) for strong cross-scroll sheet-depth robustness
    shifts = rng.integers(-3, 4, size=batch_size)
    z_base = torch.arange(16, device=device)
    for i, sh in enumerate(shifts):
        if sh != 0:
            idx = (z_base + int(sh)).clamp(0, 15)
            ct128[i] = ct128[i, idx]

    # Photometric scan-transfer augmentation
    gain = torch.as_tensor(rng.uniform(0.80, 1.20, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    bias = torch.as_tensor(rng.uniform(-14.0, 14.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    ct128 = (ct128 * gain + bias + torch.randn_like(ct128) * 3.5).clamp(0.0, 255.0)
    x = prepare_tile_inputs_16(ct128, q10_t, iqr_t)
    return x, lb128


@torch.inference_mode()
def infer_dense_map_128(model, ct_16hw, q10, iqr, stride=64, batch_size=16, device="cuda"):
    """Sliding-window dense 128x128 inference with Hann blending + 4-way rotation TTA."""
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

    win = np.hanning(128).astype(np.float32)
    win2d = np.outer(win, win) + 1e-3
    acc = np.zeros((hp, wp), dtype=np.float32)
    wgt = np.zeros((hp, wp), dtype=np.float32)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        batch_c = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 128, x : x + 128] for y, x in batch_c]).astype(np.float32)
        t = torch.from_numpy(arr).to(device)
        x_in = prepare_tile_inputs_16(t, q10, iqr)
        pred = torch.zeros((len(batch_c), 128, 128), device=device, dtype=torch.float32)
        for k in range(4):
            with torch.autocast("cuda", torch.bfloat16):
                pk = model(x_in.rot90(k, (-2, -1)))
            pred += pk.float().rot90(-k, (-2, -1))
        pred = (pred / 4.0).cpu().numpy()
        for (y, x), p in zip(batch_c, pred, strict=True):
            acc[y : y + 128, x : x + 128] += p * win2d
            wgt[y : y + 128, x : x + 128] += win2d
    out = acc / np.maximum(wgt, 1e-6)
    return out[pad : pad + h, pad : pad + w]


def train_v2_arm(mode, pretrain_ckpt, train_items, val_items, eval_841, eval_1447, max_steps=16000, min_steps=10000, batch_size=16, device="cuda"):
    print(f"\n=== V2 UPGRADE ARM: {mode} (128x128x16 + z_peak + FPN, min={min_steps}, max={max_steps}) ===", flush=True)
    init(31)
    backbone = WideDenseViT128(width=192, depth=6, heads=6)
    if mode != "scratch_fpn":
        backbone.load_from_64_ckpt(pretrain_ckpt)
    model = WideInkSegmenterV2(backbone, mode).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if mode in ("unfreeze_top2_fpn", "full_finetune_fpn"):
        bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
        other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        bb_lr = 1.5e-4 if mode == "full_finetune_fpn" else 1.2e-4
        opt = torch.optim.AdamW(
            [{"params": bb_params, "lr": bb_lr}, {"params": other_params, "lr": 6e-4}],
            weight_decay=0.02,
            fused=True,
        )
    elif mode == "scratch_fpn":
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.02, fused=True)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6e-4, weight_decay=0.02, fused=True)

    warmup = 400
    base_lrs = [g["lr"] for g in opt.param_groups]
    rng = np.random.default_rng(2026)

    rng_v = np.random.default_rng(9991)
    val_batches = [sample_dense_batch_128(val_items, batch_size, rng_v, device) for _ in range(16)]

    t0 = time.monotonic()
    history = []
    window_losses = []
    best_tr_win = float("inf")
    best_val_loss = float("inf")
    best_val_step = 0
    best_state = None
    quiet_windows = 0
    final_step = max_steps

    for step in range(1, max_steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, max_steps - warmup)))
        for g, blr in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = blr * scale

        model.train()
        if mode == "attn_adapter_fpn":
            model.backbone.eval()

        x, lb = sample_dense_batch_128(train_items, batch_size, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = masked_bce_dice(model(x), lb)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
        opt.step()
        window_losses.append(float(loss.detach()))

        if step % 1000 == 0 or step == max_steps:
            tr_mean = float(np.mean(window_losses))
            window_losses.clear()
            model.eval()
            with torch.inference_mode():
                vl = []
                for vx, vlb in val_batches:
                    with torch.autocast("cuda", torch.bfloat16):
                        vl.append(float(masked_bce_dice(model(vx), vlb)))
                val_mean = float(np.mean(vl))
            elapsed = time.monotonic() - t0
            history.append({"step": step, "sec": round(elapsed, 1), "train_loss": tr_mean, "donor_val_loss": val_mean, "lr": opt.param_groups[-1]["lr"]})
            if val_mean < best_val_loss:
                best_val_loss = val_mean
                best_val_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if tr_mean < best_tr_win * 0.995:
                best_tr_win = tr_mean
                quiet_windows = 0
            else:
                quiet_windows += 1
            print(f"  [{mode:18s}] step={step:5d}/{max_steps} ({elapsed:5.1f}s) tr={tr_mean:.4f} val={val_mean:.4f} (best={best_val_loss:.4f}@{best_val_step}) quiet={quiet_windows}", flush=True)
            if step >= min_steps and quiet_windows >= 3:
                final_step = step
                print(f"  [{mode}] Stabilized at step {step}.", flush=True)
                break

    # Load best donor-val checkpoint (strictly selected on training-scroll val split, zero target peeking)
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  [{mode}] Evaluating best donor-val checkpoint from step {best_val_step} (val_loss={best_val_loss:.4f})", flush=True)

    # Evaluate zero-shot on unseen z_peak-aligned PHerc0841
    preds_841, truth_841 = [], []
    for it in eval_841:
        pmap = infer_dense_map_128(model, it["ct"], it["q10"], it["iqr"], stride=64, device=device)
        m = it["mask"] > 0
        preds_841.append(pmap[m])
        truth_841.append(it["mask"][m] == 2)
    p841, t841 = np.concatenate(preds_841), np.concatenate(truth_841)
    res = {
        "trainable_params": int(trainable),
        "final_step": int(final_step),
        "history": history,
        "PHerc0841": {
            "ap": float(average_precision_score(t841, p841)),
            "auc": float(roc_auc_score(t841, p841)),
            "prev": float(t841.mean()),
        },
    }

    viz_w058 = None
    for w_item in eval_1447:
        pmap = infer_dense_map_128(model, w_item["ct"], w_item["q10"], w_item["iqr"], stride=64, device=device)
        pmap_rev = infer_dense_map_128(model, w_item["ct"][::-1].copy(), w_item["q10"], w_item["iqr"], stride=64, device=device)
        m = w_item["mask"]
        res[w_item["name"]] = {
            "ap": float(average_precision_score(w_item["ink"][m], pmap[m])),
            "auc": float(roc_auc_score(w_item["ink"][m], pmap[m])),
            "rev_auc_null": float(roc_auc_score(w_item["ink"][m], pmap_rev[m])),
            "rev_ap_null": float(average_precision_score(w_item["ink"][m], pmap_rev[m])),
        }
        if w_item["name"] == "PHerc1447_w058":
            viz_w058 = pmap

    print(
        f"  V2 RESULT [{mode:18s} @ {final_step:5d}] "
        f"PHerc0841 AP={res['PHerc0841']['ap']:.3f} AUC={res['PHerc0841']['auc']:.3f} | "
        f"1447_w058 AP={res['PHerc1447_w058']['ap']:.3f} AUC={res['PHerc1447_w058']['auc']:.3f} (rev={res['PHerc1447_w058']['rev_auc_null']:.3f}) | "
        f"1447_w060 AP={res['PHerc1447_w060']['ap']:.3f} AUC={res['PHerc1447_w060']['auc']:.3f} (rev={res['PHerc1447_w060']['rev_auc_null']:.3f})",
        flush=True,
    )
    torch.save(model.state_dict(), OUT_V2 / f"seg_{mode}.pt")
    return res, viz_w058


def save_v2_figure(w058_item, viz_maps, results, out_path):
    m = w058_item["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 384), min(m.shape[0], cy + 384)
    x0, x1 = max(0, cx - 640), min(m.shape[1], cx + 640)

    panels = [
        ("z_peak-aligned CT (plane 7)", w058_item["ct"][7, y0:y1, x0:x1], "gray", None),
        ("Ground-truth ink (w058)", w058_item["ink"][y0:y1, x0:x1].astype(float), "gray", None),
    ]
    for mode, label in [
        ("attn_adapter_fpn", "V2 Frozen + Attn Adapter + FPN"),
        ("unfreeze_top2_fpn", "V2 Unfreeze Top-2 + FPN"),
        ("full_finetune_fpn", "V2 Full Finetune + FPN"),
        ("scratch_fpn", "V2 Matched Scratch + FPN"),
    ]:
        if mode in viz_maps and viz_maps[mode] is not None:
            r = results[mode]["PHerc1447_w058"]
            prob = 1.0 / (1.0 + np.exp(-np.clip(viz_maps[mode][y0:y1, x0:x1], -10, 10)))
            panels.append((f"{label}\nAUC={r['auc']:.3f} AP={r['ap']:.3f} (rev={r['rev_auc_null']:.2f})", prob, "magma", (0, 1)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), dpi=140)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, img, cmap, clim) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap, vmin=None if clim is None else clim[0], vmax=None if clim is None else clim[1])
        ax.set_title(title, fontsize=10)
    fig.suptitle("V2 Upgrade (128x128x16 + z_peak alignment + Multiscale FPN + Attn Adapter) — Zero-shot on unseen PHerc. 1447 w058", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved V2 visual comparison to {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrain-ckpt", type=Path, default=OUT / "wide_vit_8000.pt")
    p.add_argument("--max-steps", type=int, default=16000)
    p.add_argument("--min-steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    OUT_V2.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    print("Loading & z_peak-aligning donor tiles (PHerc0814 + PHerc0009B) and unseen test scrolls (PHerc0841 + PHerc1447)...", flush=True)
    all_donors = load_supervised_studio_tiles(TRAIN_SCROLLS, max_tiles_per_scroll=250, seed=42)
    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_winding("w058"), load_pherc1447_winding("w060")]

    # Apply unsupervised z_peak sheet alignment to ALL tiles & canvases (using ZERO ink labels!)
    t0 = time.monotonic()
    zpeaks = {}
    for group_name, items in [("donors", all_donors), ("PHerc0841", eval_841)]:
        for it in items:
            it["ct"], zp = align_stack_to_sheet_peak(it["ct"], target_plane=7.0)
            zpeaks.setdefault(it["scroll"], []).append(zp)
            # Re-filter anchors to keep 92px border for 184x184 crop
            has_sup = (it["mask"] > 0).reshape(32, 16, 32, 16).any((1, 3))
            ys, xs = np.nonzero(has_sup[6:26, 6:26])
            if len(ys) > 0:
                it["anchors"] = np.stack(((ys + 6) * 16 + 8, (xs + 6) * 16 + 8), axis=-1)
    for w_item in eval_1447:
        w_item["ct"], zp = align_stack_to_sheet_peak(w_item["ct"], target_plane=7.0)
        zpeaks[w_item["name"]] = [zp]
    print(f"z_peak alignment done in {time.monotonic() - t0:.1f}s! Median detected raw z_peak by scroll:", {k: round(float(np.median(v)), 2) for k, v in zpeaks.items()}, flush=True)

    train_items, val_items = split_train_val_tiles(all_donors, val_frac=0.12)

    results = {}
    viz = {}
    for mode in ("attn_adapter_fpn", "unfreeze_top2_fpn", "full_finetune_fpn", "scratch_fpn"):
        res, vm = train_v2_arm(
            mode,
            args.pretrain_ckpt,
            train_items,
            val_items,
            eval_841,
            eval_1447,
            max_steps=args.max_steps,
            min_steps=args.min_steps,
            batch_size=args.batch,
        )
        results[mode] = res
        viz[mode] = vm

    write_json(OUT_V2 / "v2_upgrade_results.json", results)
    save_v2_figure(eval_1447[0], viz, results, OUT_V2 / "comparison_v2_1447_w058.png")
    print(f"\nSaved Phase 2 V2 upgrade results to {OUT_V2 / 'v2_upgrade_results.json'}", flush=True)


if __name__ == "__main__":
    main()
