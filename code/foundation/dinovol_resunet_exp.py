"""Singly & jointly benchmark 215.9M DINOvol v2 and a 3D->2D ResUNet+Attention model on unseen scrolls PHerc0841 & PHerc1447."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dino_surface import load_backbone as load_dinovol
from plane_scale_train import write_json
from plane_ssl import ROOT, init
from wide_dense_adapt import (
    load_pherc1447_winding,
    load_supervised_studio_tiles,
    prepare_tile_inputs_16,
)
from wide_dense_converge import split_train_val_tiles
from wide_dense_pretrain import TRAIN_SCROLLS

OUT = ROOT / "outputs/foundation/dinovol_resunet"


def dinovol_robust_norm(ct16):
    """Exact GPU equivalent of dino_surface.normalization on (B, 16, H, W) raw CT (clipped at 200)."""
    # Clip at 200 to match donor/DINOvol convention
    x = ct16.float().clamp(0.0, 200.0)
    flat = x.reshape(len(x), -1)
    # 1st and 99th percentile on stride-4 subsample for speed (exact on 65k voxels)
    sub = flat[:, ::4]
    lo = torch.quantile(sub, 0.01, dim=1, keepdim=True)
    hi = torch.quantile(sub, 0.99, dim=1, keepdim=True)
    v = flat.clamp(min=lo, max=hi)
    sub_v = v[:, ::4]
    mid = sub_v.median(dim=1, keepdim=True).values
    mad = (sub_v - mid).abs().median(dim=1, keepdim=True).values * 1.4826
    fallback = v.std(dim=1, keepdim=True).clamp_min(1.0)
    scale = torch.where(mad > 1e-4, mad, fallback)
    normed = ((v - mid) / scale).clamp(-8.0, 8.0)
    return normed.reshape(len(x), 1, 16, ct16.shape[-2], ct16.shape[-1])


class ResBlock3d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
        )
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.gelu(self.net(x) + self.skip(x))


class ResBlock2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.gelu(self.net(x) + self.skip(x))


class DinoLinearHead(nn.Module):
    """Minimal baseline: 1x1 linear projection of frozen 2x864=1728 DINOvol tokens + bilinear upsample."""

    def __init__(self, dino_dim=1728):
        super().__init__()
        self.norm = nn.LayerNorm(dino_dim)
        self.proj = nn.Linear(dino_dim, 1)

    def forward(self, x_raw, dino_grid):
        # dino_grid: (B, 1728, 16, 16)
        b, c, h, w = dino_grid.shape
        tok = dino_grid.flatten(2).transpose(1, 2)
        logits = self.proj(self.norm(tok)).transpose(1, 2).reshape(b, 1, h, w)
        return F.interpolate(logits, size=(128, 128), mode="bilinear", align_corners=False)[:, 0]


class DinoAttnFPNHead(nn.Module):
    """Arm A (Lever 1 alone): Frozen 215.9M DINOvol v2 -> Attention Adapter + Multiscale Conv Upsample."""

    def __init__(self, dino_dim=1728, width=320):
        super().__init__()
        self.in_norm = nn.LayerNorm(dino_dim)
        self.in_proj = nn.Linear(dino_dim, width)
        self.pos = nn.Parameter(torch.zeros(1, 256, width))
        nn.init.normal_(self.pos, std=0.02)
        self.attn = nn.Sequential(
            nn.TransformerEncoderLayer(width, 8, width * 3, dropout=0.1, activation="gelu", batch_first=True, norm_first=True),
            nn.TransformerEncoderLayer(width, 8, width * 3, dropout=0.1, activation="gelu", batch_first=True, norm_first=True),
        )
        self.out_norm = nn.LayerNorm(width)
        self.up1 = ResBlock2d(width, 160)   # 32x32
        self.up2 = ResBlock2d(160, 80)      # 64x64
        self.up3 = ResBlock2d(80, 48)       # 128x128
        self.head = nn.Conv2d(48, 1, 1)

    def forward(self, x_raw, dino_grid):
        b, c, h, w = dino_grid.shape
        tok = self.in_proj(self.in_norm(dino_grid.flatten(2).transpose(1, 2))) + self.pos
        tok = self.out_norm(self.attn(tok))
        f = tok.transpose(1, 2).reshape(b, -1, 16, 16)
        f = self.up1(F.interpolate(f, size=(32, 32), mode="bilinear", align_corners=False))
        f = self.up2(F.interpolate(f, size=(64, 64), mode="bilinear", align_corners=False))
        f = self.up3(F.interpolate(f, size=(128, 128), mode="bilinear", align_corners=False))
        return self.head(f)[:, 0]


class ResUNetAttn(nn.Module):
    """Arm B (ResUNet+Attn alone) & Arm C (Joint DINOvol v2 + ResUNet+Attn) on 16x128x128 raw slices."""

    def __init__(self, use_dino=False, dino_dim=1728, bot_w=320):
        super().__init__()
        self.use_dino = use_dino
        # Deep 3D multiscale encoder preserving signed depth order at every scale
        self.e0 = nn.Sequential(nn.Conv3d(2, 24, 3, padding=1, bias=False), nn.GroupNorm(6, 24), nn.GELU(), ResBlock3d(24, 24))
        self.s0_down_z = nn.Conv3d(24, 24, kernel_size=(3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s0_proj = nn.Sequential(nn.Conv2d(24 * 8, 48, 1, bias=False), nn.GroupNorm(6, 48), nn.GELU())

        self.e1 = nn.Sequential(nn.Conv3d(24, 48, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 48), nn.GELU(), ResBlock3d(48, 48), ResBlock3d(48, 48))
        self.s1_down_z = nn.Conv3d(48, 48, kernel_size=(3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s1_proj = nn.Sequential(nn.Conv2d(48 * 4, 96, 1, bias=False), nn.GroupNorm(8, 96), nn.GELU())

        self.e2 = nn.Sequential(nn.Conv3d(48, 96, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 96), nn.GELU(), ResBlock3d(96, 96), ResBlock3d(96, 96))
        self.s2_down_z = nn.Conv3d(96, 96, kernel_size=(3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s2_proj = nn.Sequential(nn.Conv2d(96 * 2, 192, 1, bias=False), nn.GroupNorm(8, 192), nn.GELU())

        self.e3 = nn.Sequential(nn.Conv3d(96, 192, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 192), nn.GELU(), ResBlock3d(192, 192), ResBlock3d(192, 192))
        self.bot_proj = nn.Sequential(nn.Conv2d(192 * 2, bot_w, 1, bias=False), nn.GroupNorm(8, bot_w), nn.GELU())

        if use_dino:
            self.dino_norm = nn.LayerNorm(dino_dim)
            self.dino_proj = nn.Linear(dino_dim, bot_w)
            self.fuse = nn.Sequential(nn.Linear(bot_w * 2, bot_w), nn.LayerNorm(bot_w), nn.GELU())
            self.dino_gate = nn.Parameter(torch.tensor(0.5))

        self.pos = nn.Parameter(torch.zeros(1, 256, bot_w))
        nn.init.normal_(self.pos, std=0.02)
        self.attn = nn.Sequential(
            nn.TransformerEncoderLayer(bot_w, 8, bot_w * 3, dropout=0.1, activation="gelu", batch_first=True, norm_first=True),
            nn.TransformerEncoderLayer(bot_w, 8, bot_w * 3, dropout=0.1, activation="gelu", batch_first=True, norm_first=True),
        )
        self.bot_norm = nn.LayerNorm(bot_w)

        # Symmetric multiscale 2D U-Net decoder
        self.d2 = nn.Sequential(ResBlock2d(bot_w + 192, 192), ResBlock2d(192, 192))
        self.d1 = nn.Sequential(ResBlock2d(192 + 96, 96), ResBlock2d(96, 96))
        self.d0 = nn.Sequential(ResBlock2d(96 + 48, 48), ResBlock2d(48, 48))
        self.head = nn.Conv2d(48, 1, 1)

    def forward(self, x, dino_grid=None):
        # x: (B, 2, 16, 128, 128)
        b = x.shape[0]
        f0 = self.e0(x)  # (B, 24, 16, 128, 128)
        s0 = self.s0_proj(self.s0_down_z(f0).reshape(b, -1, 128, 128))

        f1 = self.e1(f0)  # (B, 48, 8, 64, 64)
        s1 = self.s1_proj(self.s1_down_z(f1).reshape(b, -1, 64, 64))

        f2 = self.e2(f1)  # (B, 96, 4, 32, 32)
        s2 = self.s2_proj(self.s2_down_z(f2).reshape(b, -1, 32, 32))

        f3 = self.e3(f2)  # (B, 192, 2, 16, 16)
        bot = self.bot_proj(f3.reshape(b, -1, 16, 16))  # (B, bot_w, 16, 16)
        tok = bot.flatten(2).transpose(1, 2)  # (B, 256, bot_w)

        if self.use_dino:
            d_tok = self.dino_proj(self.dino_norm(dino_grid.flatten(2).transpose(1, 2)))
            tok = tok + torch.tanh(self.dino_gate) * self.fuse(torch.cat([tok, d_tok], dim=-1))

        tok = self.bot_norm(self.attn(tok + self.pos))
        u3 = tok.transpose(1, 2).reshape(b, -1, 16, 16)

        u2 = self.d2(torch.cat([F.interpolate(u3, size=(32, 32), mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=(64, 64), mode="bilinear", align_corners=False), s1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=(128, 128), mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u0)[:, 0]  # (B, 128, 128)


def central96_bce_dice(logits, labels):
    """Studio-style central-96 masked 0.5*BCE + 0.5*SoftDice (ignores truncated 16px border & label==0)."""
    lg = logits[:, 16:112, 16:112]
    lb = labels[:, 16:112, 16:112]
    valid = lb > 0
    if valid.sum() == 0:
        return logits.sum() * 0.0
    tgt = (lb == 2).float()
    bce = F.binary_cross_entropy_with_logits(lg[valid], tgt[valid])
    prob = torch.sigmoid(lg) * valid.float()
    t = tgt * valid.float()
    # Per-example soft dice averaged over examples with valid pixels
    inter = (prob * t).sum((1, 2))
    denom = prob.sum((1, 2)) + t.sum((1, 2))
    has = valid.any((1, 2))
    dice = 1.0 - ((2.0 * inter[has] + 1.0) / (denom[has] + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice


def sample_raw_batch_128(train_items, batch_size, rng, device, augment=True):
    """Sample balanced RAW 184x184 -> continuously rotated 128x128x16 crops (NO z_peak warp, +-2 depth jitter)."""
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

    if augment:
        angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=batch_size), device=device, dtype=torch.float32)
        fh = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
        fv = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
    else:
        angles = torch.zeros(batch_size, device=device, dtype=torch.float32)
        fh = torch.zeros(batch_size, device=device, dtype=torch.bool)
        fv = torch.zeros(batch_size, device=device, dtype=torch.bool)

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

    if augment:
        # +-2 plane depth jitter (never flips z!) to handle cross-scroll sheet-offset shifts cleanly
        shifts = rng.integers(-2, 3, size=batch_size)
        z_base = torch.arange(16, device=device)
        for i, sh in enumerate(shifts):
            if sh != 0:
                ct128[i] = ct128[i, (z_base + int(sh)).clamp(0, 15)]
        # Scan-transfer photometric jitter
        gain = torch.as_tensor(rng.uniform(0.80, 1.20, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        bias = torch.as_tensor(rng.uniform(-14.0, 14.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        ct128 = (ct128 * gain + bias + torch.randn_like(ct128) * 3.0).clamp(0.0, 255.0)

    x_res = prepare_tile_inputs_16(ct128, q10_t, iqr_t)  # (B, 2, 16, 128, 128)
    x_dino = dinovol_robust_norm(ct128)                  # (B, 1, 16, 128, 128)
    return x_res, x_dino, lb128


@torch.no_grad()
def extract_dino_grid(dino_enc, x_dino):
    """Run frozen DINOvol v2 -> (B, 1728, 16, 16) keeping BOTH upper & lower depth token layers."""
    with torch.autocast("cuda", torch.bfloat16):
        tok = dino_enc.forward_features(x_dino, view_kind="global")["x_norm_patchtokens"]
    # tok: (B, 2*16*16=512, 864) -> preserve depth order (2, 864) = 1728 channels at 16x16!
    return tok.reshape(len(x_dino), 2, 16, 16, 864).permute(0, 1, 4, 2, 3).reshape(len(x_dino), 1728, 16, 16).float()


@torch.inference_mode()
def infer_all_models_on_canvas(dino_enc, models, ct_16hw, q10, iqr, stride=64, batch_size=16, device="cuda"):
    """Shared sliding-window inference (single DINOvol pass + 2-way TTA for speed) across all 4 arms."""
    for m in models.values():
        m.eval()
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

    # Central-focused Hann window (zeroes outer 8px border where context is truncated)
    win = np.zeros(128, dtype=np.float32)
    win[8:120] = np.hanning(112).astype(np.float32) + 1e-3
    win2d = np.outer(win, win)
    accs = {k: np.zeros((hp, wp), dtype=np.float32) for k in models}
    wgt = np.zeros((hp, wp), dtype=np.float32)
    coords = [(y, x) for y in ys for x in xs]

    for i in range(0, len(coords), batch_size):
        batch_c = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 128, x : x + 128] for y, x in batch_c]).astype(np.float32)
        t = torch.from_numpy(arr).to(device)
        x_res = prepare_tile_inputs_16(t, q10, iqr)
        x_dino = dinovol_robust_norm(t)
        preds = {k: torch.zeros((len(batch_c), 128, 128), device=device, dtype=torch.float32) for k in models}
        # 2-way rotation TTA (0 deg & 90 deg) for clean speed/accuracy balance
        for krot in (0, 1):
            xr = x_res.rot90(krot, (-2, -1)) if krot else x_res
            xd = x_dino.rot90(krot, (-2, -1)) if krot else x_dino
            dg = extract_dino_grid(dino_enc, xd)
            for name, m in models.items():
                with torch.autocast("cuda", torch.bfloat16):
                    p = m(xr, dg)
                p = p.float().rot90(-krot, (-2, -1)) if krot else p.float()
                preds[name] += p * 0.5
        for name in models:
            p_np = preds[name].cpu().numpy()
            for (y, x), p in zip(batch_c, p_np, strict=True):
                accs[name][y : y + 128, x : x + 128] += p * win2d
        for (y, x) in batch_c:
            wgt[y : y + 128, x : x + 128] += win2d

    return {k: (accs[k] / np.maximum(wgt, 1e-6))[pad : pad + h, pad : pad + w] for k in models}


def save_figure(w058_item, viz_maps, results, out_path):
    m = w058_item["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 384), min(m.shape[0], cy + 384)
    x0, x1 = max(0, cx - 640), min(m.shape[1], cx + 640)

    panels = [
        ("Raw CT (plane 6)", w058_item["ct"][6, y0:y1, x0:x1], "gray", None),
        ("Ground-truth ink (w058)", w058_item["ink"][y0:y1, x0:x1].astype(float), "gray", None),
    ]
    for k, label in [
        ("dinovol_linear", "DINOvol v2 (215M) + Linear"),
        ("dinovol_attn_fpn", "Arm A: DINOvol v2 + Attn FPN"),
        ("resunet_attn_only", "Arm B: ResUNet+Attn (Scratch)"),
        ("joint_dinovol_resunet", "Arm C: Joint DINOvol + ResUNet+Attn"),
    ]:
        r = results[k]["PHerc1447_w058"]
        prob = 1.0 / (1.0 + np.exp(-np.clip(viz_maps[k][y0:y1, x0:x1], -10, 10)))
        panels.append((f"{label}\nAUC={r['auc']:.3f} AP={r['ap']:.3f} (rev={r['rev_auc_null']:.2f})", prob, "magma", (0, 1)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), dpi=140)
    for ax, (title, img, cmap, clim) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap, vmin=None if clim is None else clim[0], vmax=None if clim is None else clim[1])
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Singly vs. Jointly: 215.9M DINOvol v2 & 3D->2D ResUNet+Attn — Zero-shot on unseen PHerc. 1447 w058", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=31)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    init(args.seed)

    print("Loading 600 supervised donor tiles (PHerc0814 + PHerc0009B) & unseen test scrolls (PHerc0841 + PHerc1447)...", flush=True)
    all_donors = load_supervised_studio_tiles(TRAIN_SCROLLS, max_tiles_per_scroll=300, seed=42)
    for it in all_donors:
        has_sup = (it["mask"] > 0).reshape(32, 16, 32, 16).any((1, 3))
        ys, xs = np.nonzero(has_sup[6:26, 6:26])
        if len(ys) > 0:
            it["anchors"] = np.stack(((ys + 6) * 16 + 8, (xs + 6) * 16 + 8), axis=-1)
    train_items, val_items = split_train_val_tiles(all_donors, val_frac=0.12)
    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_winding("w058"), load_pherc1447_winding("w060")]

    print("Loading frozen 215.9M DINOvol v2 backbone...", flush=True)
    dino_enc = load_dinovol("dino", torch.device("cuda"))

    # Build all 4 arms with identical seed & train jointly on identical batches (single DINOvol forward pass!)
    models = {
        "dinovol_linear": DinoLinearHead().cuda(),
        "dinovol_attn_fpn": DinoAttnFPNHead().cuda(),
        "resunet_attn_only": ResUNetAttn(use_dino=False).cuda(),
        "joint_dinovol_resunet": ResUNetAttn(use_dino=True).cuda(),
    }
    param_counts = {k: sum(p.numel() for p in m.parameters() if p.requires_grad) for k, m in models.items()}
    print("Trainable parameters per arm:", param_counts, flush=True)

    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=(1e-3 if k == "dinovol_linear" else args.lr), weight_decay=0.02, fused=True)
        for k, m in models.items()
    }
    base_lrs = {k: opts[k].param_groups[0]["lr"] for k in models}
    warmup = 400

    # Pre-build fixed donor validation batches & precompute their DINOvol grids ONCE!
    print("Precomputing fixed donor-validation batches...", flush=True)
    rng_v = np.random.default_rng(9991)
    val_batches = []
    for _ in range(16):
        vx_res, vx_dino, vlb = sample_raw_batch_128(val_items, args.batch, rng_v, "cuda", augment=False)
        vdg = extract_dino_grid(dino_enc, vx_dino)
        val_batches.append((vx_res.cpu(), vdg.cpu(), vlb.cpu()))

    rng = np.random.default_rng(2026)
    t0 = time.monotonic()
    tr_acc = {k: [] for k in models}
    history = {k: [] for k in models}
    best_val = {k: float("inf") for k in models}
    best_step = {k: 0 for k in models}
    best_state = {k: None for k in models}

    for step in range(1, args.steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        for k in models:
            opts[k].param_groups[0]["lr"] = base_lrs[k] * scale
            models[k].train()

        x_res, x_dino, lb = sample_raw_batch_128(train_items, args.batch, rng, "cuda", augment=True)
        # Single shared DINOvol v2 forward pass per batch!
        dino_grid = extract_dino_grid(dino_enc, x_dino)

        for k, m in models.items():
            opts[k].zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                logits = m(x_res, dino_grid)
                loss = central96_bce_dice(logits, lb)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opts[k].step()
            tr_acc[k].append(float(loss.detach()))

        if step % 1000 == 0 or step == 500 or step == args.steps:
            elapsed = time.monotonic() - t0
            msg = [f"step={step:5d}/{args.steps} ({elapsed:6.1f}s)"]
            for k, m in models.items():
                m.eval()
                tr_m = float(np.mean(tr_acc[k]))
                tr_acc[k].clear()
                vl = []
                with torch.inference_mode():
                    for vxr, vdg, vlb in val_batches:
                        with torch.autocast("cuda", torch.bfloat16):
                            vl.append(float(central96_bce_dice(m(vxr.cuda(), vdg.cuda()), vlb.cuda())))
                val_m = float(np.mean(vl))
                history[k].append({"step": step, "sec": round(elapsed, 1), "train": tr_m, "donor_val": val_m})
                if val_m < best_val[k]:
                    best_val[k] = val_m
                    best_step[k] = step
                    best_state[k] = {p_k: p_v.detach().cpu().clone() for p_k, p_v in m.state_dict().items()}
                msg.append(f"{k[:11]}={tr_m:.3f}/{val_m:.3f}*{best_step[k]//1000}k")
            print(" | ".join(msg), flush=True)

    # Load best donor-val checkpoint for each arm (zero target peeking!) and save weights
    for k, m in models.items():
        if best_state[k] is not None:
            m.load_state_dict(best_state[k])
        torch.save(m.state_dict(), OUT / f"{k}_best.pt")

    print("\n=== ZERO-SHOT EVALUATION ON UNSEEN SCROLLS PHerc0841 & PHerc1447 ===", flush=True)
    results = {
        k: {"trainable_params": param_counts[k], "best_donor_val_step": best_step[k], "best_donor_val_loss": best_val[k], "history": history[k]}
        for k in models
    }

    # 1) PHerc0841 (48 tiles, shared DINOvol pass!)
    preds_841 = {k: [] for k in models}
    truth_841 = []
    t_e = time.monotonic()
    for it in eval_841:
        pmaps = infer_all_models_on_canvas(dino_enc, models, it["ct"], it["q10"], it["iqr"], stride=64)
        m = it["mask"] > 0
        truth_841.append(it["mask"][m] == 2)
        for k in models:
            preds_841[k].append(pmaps[k][m])
    t841 = np.concatenate(truth_841)
    for k in models:
        p841 = np.concatenate(preds_841[k])
        results[k]["PHerc0841"] = {
            "ap": float(average_precision_score(t841, p841)),
            "auc": float(roc_auc_score(t841, p841)),
            "prev": float(t841.mean()),
            "n_pixels": int(len(t841)),
        }
    print(f"Evaluated PHerc0841 (48 tiles) in {time.monotonic() - t_e:.1f}s", flush=True)

    # 2) PHerc1447 w058 & w060 (both forward & reversed-depth null!)
    viz_w058 = None
    for w_item in eval_1447:
        t_w = time.monotonic()
        pmaps = infer_all_models_on_canvas(dino_enc, models, w_item["ct"], w_item["q10"], w_item["iqr"], stride=64)
        pmaps_rev = infer_all_models_on_canvas(dino_enc, models, w_item["ct"][::-1].copy(), w_item["q10"], w_item["iqr"], stride=64)
        m = w_item["mask"]
        for k in models:
            results[k][w_item["name"]] = {
                "ap": float(average_precision_score(w_item["ink"][m], pmaps[k][m])),
                "auc": float(roc_auc_score(w_item["ink"][m], pmaps[k][m])),
                "rev_auc_null": float(roc_auc_score(w_item["ink"][m], pmaps_rev[k][m])),
                "rev_ap_null": float(average_precision_score(w_item["ink"][m], pmaps_rev[k][m])),
                "prev": float(w_item["ink"][m].mean()),
            }
        if w_item["name"] == "PHerc1447_w058":
            viz_w058 = pmaps
        print(f"Evaluated {w_item['name']} (fwd + rev) in {time.monotonic() - t_w:.1f}s", flush=True)

    print("\n--- FINAL SUMMARY TABLE (ZERO-SHOT UNSEEN SCROLLS) ---", flush=True)
    for k in models:
        r = results[k]
        print(
            f"  [{k:22s} @{r['best_donor_val_step']:4d}] "
            f"PHerc0841 AP={r['PHerc0841']['ap']:.3f} AUC={r['PHerc0841']['auc']:.3f} | "
            f"1447_w058 AP={r['PHerc1447_w058']['ap']:.3f} AUC={r['PHerc1447_w058']['auc']:.3f} (rev={r['PHerc1447_w058']['rev_auc_null']:.3f}) | "
            f"1447_w060 AP={r['PHerc1447_w060']['ap']:.3f} AUC={r['PHerc1447_w060']['auc']:.3f} (rev={r['PHerc1447_w060']['rev_auc_null']:.3f})",
            flush=True,
        )

    write_json(OUT / "results.json", results)
    save_figure(eval_1447[0], viz_w058, results, OUT / "comparison_1447_w058.png")
    print(f"\nSaved full results to {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
