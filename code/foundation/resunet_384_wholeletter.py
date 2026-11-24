"""Whole-Letter 384x384 5-Stage 3D->2D ResUNet + 2D-RoPE SwiGLU + Robust MAD/dz Norm + Full 2,133 Donor Tiles (incl. Pure Bare-Papyrus Negatives).

Directly targets the 'visually obvious zero-shot letter' milestone on unseen PHerc1447 & PHerc0841:
- 9x wider context (384x384 = 3.7 mm vs 128x128 = 1.2 mm) spanning whole 4.4 mm letters + surrounding bare papyrus
- 5 encoder stages (16x downsampling -> 24x24 = 576 RoPE-SwiGLU global attention tokens)
- argus-v3-style per-384-crop robust MAD normalization + MAD-scaled signed z-gradient (100% scroll-invariant, zero seams)
- Uses ALL 2,133 labeled donor tiles from PHerc0814 & PHerc0009B, INCLUDING 159 pure bare-papyrus tiles to suppress background clutter
- Seamless central-320 Hann-window logit inference (stride=96, 4x rotation TTA)
"""

import argparse
import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

import a1447_lib as LIB
import letterseg as LSM
import pages as PG
from dinovol_resunet_exp import ResBlock2d, ResBlock3d
from plane_scale_corpus import OUT as SCALE_CORPUS
from plane_scale_train import write_json
from plane_ssl import init
from repro_seamless_eval import letterseg_and_ocr, seam_ratio
from resunet_pretrain_and_scale import RoPESwiGLUBlock
from wide_dense_adapt import load_pherc1447_winding, load_supervised_studio_tiles
from wide_dense_converge import split_train_val_tiles
from wide_dense_pretrain import EXCLUDED_SCROLLS, STUDIO, TRAIN_SCROLLS

OUT = ROOT / "outputs/foundation/resunet_384_wholeletter"
ART_FIG = Path("/home/lucaswiman/.gemini/antigravity-cli/brain/2f124006-2c4d-4d35-8161-3438144e3d8e/figures")


# --- 1. Scroll-Invariant Robust MAD + Signed z-Gradient Normalization on 384x384x16 Crops ---
def prepare_mad_dz_16(raw_b16hw):
    """argus-v3-style robust MAD normalization + MAD-scaled signed z-gradient over (B, 16, H, W).
    Over 384x384x16 (2.36M voxels), (median, MAD) is statistically rock-solid across sliding windows
    AND 100% invariant to cross-scroll intensity/q10 shifts!
    """
    b = raw_b16hw.shape[0]
    x = raw_b16hw.float().clamp(0.0, 255.0)
    # Stride-4 spatial subsample (~147k voxels/crop) for exact, fast quantiles on GPU
    sub = x[:, :, ::4, ::4].reshape(b, -1)
    lo = torch.quantile(sub, 0.01, dim=1).view(b, 1, 1, 1)
    hi = torch.quantile(sub, 0.99, dim=1).view(b, 1, 1, 1)
    v = x.clamp(min=lo, max=hi)
    sub_v = v[:, :, ::4, ::4].reshape(b, -1)
    med = sub_v.median(dim=1).values.view(b, 1, 1, 1)
    mad = (sub_v - med.view(b, 1)).abs().median(dim=1).values.view(b, 1, 1, 1) * 1.4826
    fallback = sub_v.std(dim=1).view(b, 1, 1, 1).clamp_min(1.0)
    scale = torch.where(mad > 1.0, mad, fallback)

    ch0 = ((v - med) / scale).clamp(-6.0, 6.0)
    z_first = v[:, :1]
    z_last = v[:, -1:]
    padded = torch.cat((z_first, v, z_last), dim=1)
    ch1 = ((padded[:, 2:] - padded[:, :-2]) / (2.0 * scale)).clamp(-4.0, 4.0)
    return torch.stack((ch0, ch1), dim=1)  # (B, 2, 16, H, W)


# --- 2. 5-Stage 3D->2D ResUNet + 2D-RoPE SwiGLU Bottleneck (16x downsampling -> 24x24 tokens on 384x384) ---
class ResUNet384Encoder(nn.Module):
    def __init__(self, ch=(24, 48, 96, 160, 256), bot_w=320, attn_layers=3, heads=8):
        super().__init__()
        c0, c1, c2, c3, c4 = ch
        self.ch = ch
        self.bot_w = bot_w

        # Stage 0: (16, 384, 384)
        self.e0 = nn.Sequential(nn.Conv3d(2, c0, 3, padding=1, bias=False), nn.GroupNorm(6, c0), nn.GELU(), ResBlock3d(c0, c0))
        self.s0_z = nn.Conv3d(c0, c0, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s0_p = nn.Sequential(nn.Conv2d(c0 * 8, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.GELU())

        # Stage 1: (8, 192, 192)
        self.e1 = nn.Sequential(nn.Conv3d(c0, c1, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c1), nn.GELU(), ResBlock3d(c1, c1), ResBlock3d(c1, c1))
        self.s1_z = nn.Conv3d(c1, c1, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s1_p = nn.Sequential(nn.Conv2d(c1 * 4, 64, 1, bias=False), nn.GroupNorm(8, 64), nn.GELU())

        # Stage 2: (4, 96, 96)
        self.e2 = nn.Sequential(nn.Conv3d(c1, c2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c2), nn.GELU(), ResBlock3d(c2, c2), ResBlock3d(c2, c2))
        self.s2_z = nn.Conv3d(c2, c2, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s2_p = nn.Sequential(nn.Conv2d(c2 * 2, 128, 1, bias=False), nn.GroupNorm(8, 128), nn.GELU())

        # Stage 3: (2, 48, 48)
        self.e3 = nn.Sequential(nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c3), nn.GELU(), ResBlock3d(c3, c3), ResBlock3d(c3, c3))
        self.s3_p = nn.Sequential(nn.Conv2d(c3 * 2, 192, 1, bias=False), nn.GroupNorm(8, 192), nn.GELU())

        # Stage 4: (1, 24, 24) -> global 2D-RoPE SwiGLU Attention across whole 3.7 mm letter window!
        self.e4 = nn.Sequential(nn.Conv3d(c3, c4, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c4), nn.GELU())
        self.e4_2d = nn.Sequential(ResBlock2d(c4, c4), ResBlock2d(c4, bot_w))
        self.bot_blocks = nn.ModuleList([RoPESwiGLUBlock(bot_w, heads=heads) for _ in range(attn_layers)])
        self.bot_norm = nn.LayerNorm(bot_w)

    def forward(self, x):
        # x: (B, 2, 16, H, W)
        b, _, _, h, w = x.shape
        f0 = self.e0(x)
        s0 = self.s0_p(self.s0_z(f0).reshape(b, -1, h, w))
        f1 = self.e1(f0)
        s1 = self.s1_p(self.s1_z(f1).reshape(b, -1, h // 2, w // 2))
        f2 = self.e2(f1)
        s2 = self.s2_p(self.s2_z(f2).reshape(b, -1, h // 4, w // 4))
        f3 = self.e3(f2)
        s3 = self.s3_p(f3.reshape(b, -1, h // 8, w // 8))
        f4 = self.e4(f3)[:, :, 0]  # (B, c4, H/16, W/16)
        bot = self.e4_2d(f4)
        bh, bw = bot.shape[-2], bot.shape[-1]
        tok = bot.flatten(2).transpose(1, 2)
        for blk in self.bot_blocks:
            tok = blk(tok, bh, bw)
        u4 = self.bot_norm(tok).transpose(1, 2).reshape(b, self.bot_w, bh, bw)
        return s0, s1, s2, s3, u4


class ResUNet384Decoder(nn.Module):
    def __init__(self, bot_w=320, out_ch=1):
        super().__init__()
        self.d3 = nn.Sequential(ResBlock2d(bot_w + 192, 192), ResBlock2d(192, 192))
        self.d2 = nn.Sequential(ResBlock2d(192 + 128, 128), ResBlock2d(128, 128))
        self.d1 = nn.Sequential(ResBlock2d(128 + 64, 64), ResBlock2d(64, 64))
        self.d0 = nn.Sequential(ResBlock2d(64 + 32, 32), ResBlock2d(32, 32))
        self.head = nn.Conv2d(32, out_ch, 1)

    def forward(self, s0, s1, s2, s3, u4):
        u3 = self.d3(torch.cat([F.interpolate(u4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u0)


class ResUNet384Seg(nn.Module):
    def __init__(self, bot_w=320, attn_layers=3):
        super().__init__()
        self.encoder = ResUNet384Encoder(bot_w=bot_w, attn_layers=attn_layers)
        self.decoder = ResUNet384Decoder(bot_w=bot_w, out_ch=1)

    def forward(self, x):
        return self.decoder(*self.encoder(x))[:, 0]


# --- 3. Load ALL 2,133 Labeled Donor Tiles (Mixed + Pure Bare-Papyrus Negative Tiles!) ---
def load_all_donor_tiles_with_bare(scrolls):
    """Load ALL mixed ink+bare tiles AND ALL pure bare-papyrus negative tiles (zero cap!)."""
    items = []
    for scroll in scrolls:
        n_mix = n_bare = 0
        for d in sorted(STUDIO.iterdir()):
            if not (d / "ct-tiles.npy").exists() or not (d / "render.json").exists():
                continue
            sel = json.loads((d / "selection.json").read_text()) if (d / "selection.json").exists() else {}
            ren = json.loads((d / "render.json").read_text())
            rec = ren.get("recipe", {})
            sc = sel.get("scroll") or (rec["url"].split("amazonaws.com/")[1].split("/")[0] if "url" in rec else "")
            if sc != scroll:
                continue
            ct = np.load(d / "ct-tiles.npy", mmap_mode="r")
            tiles = np.load(d / "tiles.npy")
            lab_full = np.load(d / "labels.npy", mmap_mode="r")
            for ti, (y0, x0) in enumerate(tiles):
                raw_m = np.asarray(lab_full[y0 : y0 + 512, x0 : x0 + 512], dtype=np.uint8)
                c1 = int((raw_m == 1).sum())
                c2 = int((raw_m == 2).sum())
                is_mix = (c1 + c2 >= 4000 and c1 >= 500 and c2 >= 500)
                is_bare = (c1 >= 4000 and c2 == 0)
                if not (is_mix or is_bare):
                    continue
                ct_tile = np.ascontiguousarray(np.asarray(ct[ti], dtype=np.uint8).transpose(2, 0, 1))
                if raw_m.shape != (512, 512):
                    m_tile = np.zeros((512, 512), dtype=np.uint8)
                    m_tile[: raw_m.shape[0], : raw_m.shape[1]] = raw_m
                else:
                    m_tile = np.ascontiguousarray(raw_m)
                items.append({
                    "scroll": scroll,
                    "dataset": d.name,
                    "ct": ct_tile,
                    "mask": m_tile,
                    "is_bare": is_bare,
                })
                if is_bare:
                    n_bare += 1
                else:
                    n_mix += 1
        print(f"  Loaded ALL {scroll}: {n_mix} mixed tiles + {n_bare} pure-bare tiles", flush=True)
    return items


def central320_bce_dice(logits, labels):
    """Supervise central 320x320 ([32:352, 32:352]) only; pure-bare crops contribute clean BCE background suppression."""
    lg = logits[:, 32:352, 32:352]
    lb = labels[:, 32:352, 32:352]
    valid = lb > 0
    if valid.sum() == 0:
        return logits.sum() * 0.0
    tgt = (lb == 2).float()
    bce = F.binary_cross_entropy_with_logits(lg[valid], tgt[valid])
    prob = torch.sigmoid(lg) * valid.float()
    t = tgt * valid.float()
    has_pos = t.sum((1, 2)) > 0.5
    if has_pos.any():
        inter = (prob * t).sum((1, 2))
        denom = prob.sum((1, 2)) + t.sum((1, 2))
        dice = 1.0 - ((2.0 * inter[has_pos] + 1.0) / (denom[has_pos] + 1.0)).mean()
        return 0.55 * bce + 0.45 * dice
    return bce


def apply_mild_void_cutout(ct384, lb384, rng, prob=0.10):
    """Occasional realistic dark delamination hole (10% of crops) -> bare=1 inside hole."""
    device = ct384.device
    yy = torch.linspace(-1.0, 1.0, 384, device=device)[:, None]
    xx = torch.linspace(-1.0, 1.0, 384, device=device)[None, :]
    for i in range(len(ct384)):
        if rng.random() >= prob:
            continue
        cy, cx = float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-0.7, 0.7))
        ry, rx = float(rng.uniform(0.06, 0.25)), float(rng.uniform(0.06, 0.25))
        ang = float(rng.uniform(0, math.pi))
        ca, sa = math.cos(ang), math.sin(ang)
        u = ((xx - cx) * ca + (yy - cy) * sa) / rx
        v = (-(xx - cx) * sa + (yy - cy) * ca) / ry
        mask = torch.clamp((1.12 - (u * u + v * v)) / 0.20, 0.0, 1.0)
        air_val = float(rng.uniform(26.0, 40.0))
        ct384[i] = ct384[i] * (1.0 - mask[None]) + (air_val + torch.randn((16, 384, 384), device=device) * 3.0) * mask[None]
        lb384[i] = torch.where(mask > 0.4, torch.ones_like(lb384[i]), lb384[i])
    return ct384, lb384


def sample_batch_384(train_items, batch_size, rng, device, augment=True, bare_frac=0.20):
    """Sample 384x384x16 crops directly from 512x512x16 donor tiles (80% mixed + 20% pure-bare, balanced across scrolls)."""
    by_sc_mix, by_sc_bare = {}, {}
    for idx, it in enumerate(train_items):
        (by_sc_bare if it["is_bare"] else by_sc_mix).setdefault(it["scroll"], []).append(idx)
    scrolls = sorted(by_sc_mix)

    raw512 = np.empty((batch_size, 16, 512, 512), dtype=np.uint8)
    lab512 = np.empty((batch_size, 1, 512, 512), dtype=np.float32)

    for i in range(batch_size):
        sc = scrolls[i % len(scrolls)]
        use_bare = augment and (rng.random() < bare_frac) and (sc in by_sc_bare) and len(by_sc_bare[sc]) > 0
        pool = by_sc_bare[sc] if use_bare else by_sc_mix[sc]
        it = train_items[pool[int(rng.integers(len(pool)))]]
        raw512[i] = it["ct"]
        lab512[i, 0] = it["mask"]

    ct_t = torch.from_numpy(raw512).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab512).to(device, dtype=torch.float32)

    # Random rotation (full 360 deg via 90-deg + fine angle), slight scale jitter (0.90..1.10), random offset inside 512x512
    if augment:
        angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=batch_size), device=device, dtype=torch.float32)
        fh = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
        fv = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
        sc_jit = torch.as_tensor(rng.uniform(0.92, 1.08, size=batch_size), device=device, dtype=torch.float32)
        tx = torch.as_tensor(rng.uniform(-0.18, 0.18, size=batch_size), device=device, dtype=torch.float32)
        ty = torch.as_tensor(rng.uniform(-0.18, 0.18, size=batch_size), device=device, dtype=torch.float32)
    else:
        angles = torch.zeros(batch_size, device=device)
        fh = torch.zeros(batch_size, device=device, dtype=torch.bool)
        fv = torch.zeros(batch_size, device=device, dtype=torch.bool)
        sc_jit = torch.ones(batch_size, device=device)
        tx = torch.zeros(batch_size, device=device)
        ty = torch.zeros(batch_size, device=device)

    scale = (384.0 / 512.0) * sc_jit
    c, s = torch.cos(angles) * scale, torch.sin(angles) * scale
    sx, sy = torch.where(fh, -1.0, 1.0), torch.where(fv, -1.0, 1.0)
    theta = torch.zeros(batch_size, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = c * sx, -s * sy, tx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = s * sx, c * sy, ty
    grid = F.affine_grid(theta, (batch_size, 1, 384, 384), align_corners=False)

    ct384 = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    lb384 = F.grid_sample(lb_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()

    if augment:
        shifts = rng.integers(-2, 3, size=batch_size)
        zb = torch.arange(16, device=device)
        for i, sh in enumerate(shifts):
            if sh != 0:
                ct384[i] = ct384[i, (zb + int(sh)).clamp(0, 15)]
        ct384, lb384 = apply_mild_void_cutout(ct384, lb384, rng, prob=0.10)
        gain = torch.as_tensor(rng.uniform(0.80, 1.20, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        bias = torch.as_tensor(rng.uniform(-16.0, 16.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        gamma = torch.as_tensor(rng.uniform(0.88, 1.12, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        ct384 = (ct384 / 255.0).clamp(1e-4, 1.0).pow(gamma) * 255.0
        ct384 = (ct384 * gain + bias + torch.randn_like(ct384) * 3.0).clamp(0.0, 255.0)

    return prepare_mad_dz_16(ct384), lb384


# --- 4. 384x384 Self-Supervised Pretraining Bank (21 Unlabeled Raw CT Scrolls + Unlabeled Donor Surfaces) ---
class Unlabeled384Bank:
    def __init__(self, max_surf=600, device="cuda"):
        self.device = torch.device(device)
        audit = json.loads((SCALE_CORPUS / "audit.json").read_text())["scrolls"]
        self.cart_chunks, self.cart_pitches = [], []
        self.cart_by_scroll = [[], []]
        for stem, meta in sorted(audit.items()):
            if meta["pitch_um"] < 7.0 or any(stem.startswith(ex) for ex in EXCLUDED_SCROLLS):
                continue
            with np.load(SCALE_CORPUS / f"{stem}.npz") as d:
                raw, lengths, shapes = d["ct"], d["lengths"], d["shapes"]
                offsets = np.r_[0, np.cumsum(lengths[:-1])]
                tr, va = [], []
                for ci in range(len(shapes)):
                    s = tuple(int(v) for v in shapes[ci])
                    if min(s) < 88:
                        continue
                    idx = len(self.cart_chunks)
                    self.cart_chunks.append(raw[offsets[ci] : offsets[ci] + lengths[ci]].reshape(s))
                    self.cart_pitches.append(float(meta["pitch_um"]))
                    (va if ci % 6 == 0 else tr).append(idx)
                if tr: self.cart_by_scroll[0].append(tr)
                if va: self.cart_by_scroll[1].append(va)

        rng = np.random.default_rng(54321)
        self.surf_tiles = [[], []]
        per_scroll = max_surf // len(TRAIN_SCROLLS)
        for scroll in TRAIN_SCROLLS:
            ds_list = []
            for d in sorted(STUDIO.iterdir()):
                if not (d / "ct-tiles.npy").exists() or not (d / "render.json").exists():
                    continue
                sel = json.loads((d / "selection.json").read_text()) if (d / "selection.json").exists() else {}
                ren = json.loads((d / "render.json").read_text())
                rec = ren.get("recipe", {})
                sc = sel.get("scroll") or (rec["url"].split("amazonaws.com/")[1].split("/")[0] if "url" in rec else "")
                if sc == scroll:
                    ds_list.append(d)
            rng.shuffle(ds_list)
            loaded = 0
            for di, d in enumerate(ds_list):
                if loaded >= per_scroll:
                    break
                ct = np.load(d / "ct-tiles.npy", mmap_mode="r")
                take = min(max(5, per_scroll // max(1, len(ds_list) // 2)), len(ct), per_scroll - loaded)
                for p in rng.choice(len(ct), size=take, replace=False):
                    tile = np.asarray(ct[p], dtype=np.uint8)
                    if (tile > 0).mean() < 0.25:
                        continue
                    self.surf_tiles[int(di % 8 == 0)].append(np.ascontiguousarray(tile.transpose(2, 0, 1)))
                    loaded += 1
        print(f"384 Pretrain bank: {len(self.cart_chunks)} Cartesian chunks ({len(self.cart_by_scroll[0])} scrolls) + {len(self.surf_tiles[0])}/{len(self.surf_tiles[1])} surf tiles", flush=True)
        # 16 x 192 x 192 physical grid (2x upsampled or tiled cleanly for 384x384 SSL on coarse chunks)
        z_um = (np.arange(16, dtype=np.float32) - 8.0) * 9.36
        xy_um = (np.arange(192, dtype=np.float32) - 95.5) * 9.36
        zz, yy, xx = np.meshgrid(z_um, xy_um, xy_um, indexing="ij")
        self.cart_grid_um = torch.from_numpy(np.stack((xx, yy, zz), -1).reshape(-1, 3)).to(self.device)

    @torch.no_grad()
    def sample_batch(self, batch_size, valid, rng):
        # 50% real 512x512->384x384 donor surfaces (unlabeled!) + 50% 21-scroll raw CT chunks reflected to 384x384
        n_surf = batch_size // 2
        n_cart = batch_size - n_surf
        pool = self.surf_tiles[int(valid)]
        raw512 = np.empty((n_surf, 16, 512, 512), dtype=np.uint8)
        for i in range(n_surf):
            raw512[i] = pool[int(rng.integers(len(pool)))]
        ct_t = torch.from_numpy(raw512).to(self.device, dtype=torch.float32)
        angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=n_surf), device=self.device, dtype=torch.float32)
        scale = 384.0 / 512.0
        c, s = torch.cos(angles) * scale, torch.sin(angles) * scale
        theta = torch.zeros(n_surf, 2, 3, device=self.device)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
        grid = F.affine_grid(theta, (n_surf, 1, 384, 384), align_corners=False)
        raw_s = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)

        scrolls = self.cart_by_scroll[int(valid)]
        raw_c = torch.empty((n_cart, 16, 384, 384), device=self.device, dtype=torch.float32)
        for i in range(n_cart):
            sc = scrolls[int(rng.integers(len(scrolls)))]
            ci = sc[int(rng.integers(len(sc)))]
            vol = self.cart_chunks[ci]
            pitch = self.cart_pitches[ci]
            a = rng.standard_normal(3).astype(np.float32); a /= np.linalg.norm(a) + 1e-8
            b = rng.standard_normal(3).astype(np.float32); b -= np.dot(b, a) * a; b /= np.linalg.norm(b) + 1e-8
            rot = torch.from_numpy(np.stack((a, b, np.cross(a, b)), axis=0)).to(self.device)
            sh = np.array(vol.shape[::-1], dtype=np.float32)
            center = torch.from_numpy(sh / 2.0 + rng.uniform(-6.0, 6.0, size=3).astype(np.float32)).to(self.device)
            xyz = center[None] + (self.cart_grid_um @ rot) / pitch
            norm_xyz = (2.0 * xyz / torch.from_numpy(sh - 1.0).to(self.device)[None] - 1.0).reshape(1, 16, 192, 192, 3)
            v_gpu = torch.from_numpy(vol).to(self.device, dtype=torch.float32)[None, None]
            c192 = F.grid_sample(v_gpu, norm_xyz, mode="bilinear", padding_mode="reflection", align_corners=True)[0, 0]
            # Tile via smooth reflection to 384x384 preserving physical voxel pitch (9.36 um!)
            raw_c[i] = F.pad(c192[None], (96, 96, 96, 96), mode="reflect")[0]

        raw = torch.cat((raw_s, raw_c), dim=0)
        return prepare_mad_dz_16(raw)


def mask_3d_blocks_384(b, device, ratio=0.45):
    """Block masks on 24x24 bottleneck grid upsampled 16x to 384x384 + 15% depth-plane dropout."""
    m24 = torch.zeros(b, 1, 24, 24, dtype=torch.bool, device=device)
    yy = torch.arange(24, device=device)[None, :, None]
    xx = torch.arange(24, device=device)[None, None, :]
    target = int(round(576 * ratio))
    for _ in range(24):
        bh = torch.randint(2, 6, (b,), device=device)
        bw = torch.randint(2, 6, (b,), device=device)
        y0 = (torch.rand(b, device=device) * (24 - bh + 1)).long()
        x0 = (torch.rand(b, device=device) * (24 - bw + 1)).long()
        box = (yy >= y0[:, None, None]) & (yy < (y0 + bh)[:, None, None]) & (xx >= x0[:, None, None]) & (xx < (x0 + bw)[:, None, None])
        need = m24.flatten(1).sum(1) < target
        m24 = torch.where(need[:, None, None, None], m24 | box[:, None], m24)
    m384 = F.interpolate(m24.float(), size=(384, 384), mode="nearest")
    dz = (torch.rand(b, 16, 1, 1, device=device) < 0.15).float()
    return m24.float(), torch.clamp(m384.unsqueeze(1) + dz.unsqueeze(1), 0.0, 1.0)


def pretrain_384(steps=2500, batch_size=8, grad_accum=2, lr=4e-4, seed=31):
    ckpt_path = OUT / f"resunet384_enc_{steps}.pt"
    if ckpt_path.exists():
        print(f"Reusing existing 384 pretrained encoder: {ckpt_path}", flush=True)
        return ckpt_path

    print(f"\n=== 384x384 3D SSL PRETRAINING ({steps} opt steps, eff_batch={batch_size*grad_accum}) ===", flush=True)
    init(seed)
    bank = Unlabeled384Bank(device="cuda")
    enc = ResUNet384Encoder(bot_w=320, attn_layers=3).cuda()
    ema_enc = copy.deepcopy(enc).eval().requires_grad_(False)
    recon_dec = ResUNet384Decoder(bot_w=320, out_ch=32).cuda()
    lat_pred = nn.Sequential(nn.Conv2d(320, 320, 1), nn.GELU(), nn.Conv2d(320, 320, 1)).cuda()

    params = list(enc.parameters()) + list(recon_dec.parameters()) + list(lat_pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.02, fused=True)
    warmup = 250
    rng = np.random.default_rng(seed)
    rng_v = np.random.default_rng(73917)
    val_batches = [bank.sample_batch(batch_size, True, rng_v).cpu() for _ in range(8)]

    t0 = time.monotonic()
    acc_r, acc_l = [], []
    for step in range(1, steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        opt.param_groups[0]["lr"] = lr * scale
        opt.zero_grad(set_to_none=True)
        sr = sl = 0.0
        for _ in range(grad_accum):
            x_clean = bank.sample_batch(batch_size, False, rng)
            m24, m3d = mask_3d_blocks_384(batch_size, x_clean.device, ratio=0.45)
            x_masked = x_clean * (1.0 - m3d)
            tgt32 = torch.cat([x_clean[:, 0], x_clean[:, 1]], dim=1)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                _, _, _, _, t_bot = ema_enc(x_clean)
                t_bot = F.layer_norm(t_bot.float(), (t_bot.shape[1], t_bot.shape[2], t_bot.shape[3]))
            with torch.autocast("cuda", torch.bfloat16):
                feats = enc(x_masked)
                pred32 = recon_dec(*feats)
                err = F.smooth_l1_loss(pred32, tgt32, beta=0.2, reduction="none")
                m32 = torch.cat([m3d[:, 0], m3d[:, 0]], dim=1)
                loss_rec = 0.80 * (err * m32).sum() / m32.sum().clamp_min(1.0) + 0.20 * (err * (1.0 - m32)).sum() / (1.0 - m32).sum().clamp_min(1.0)
                p_bot = F.layer_norm(lat_pred(feats[-1]).float(), (320, 24, 24))
                l_lat = (F.smooth_l1_loss(p_bot, t_bot, beta=0.2, reduction="none") * m24).sum() / (m24.sum().clamp_min(1.0) * 320.0)
                loss = (loss_rec + 0.5 * l_lat) / float(grad_accum)
            loss.backward()
            sr += float(loss_rec.detach()) / grad_accum
            sl += float(l_lat.detach()) / grad_accum
        nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        with torch.no_grad():
            for pe, ps in zip(ema_enc.parameters(), enc.parameters(), strict=True):
                pe.data.mul_(0.996).add_(ps.data, alpha=0.004)
        acc_r.append(sr); acc_l.append(sl)

        if step % 500 == 0 or step == steps:
            enc.eval(); recon_dec.eval()
            vr = []
            with torch.inference_mode():
                for vx in val_batches:
                    vx = vx.cuda()
                    _, vm3d = mask_3d_blocks_384(len(vx), vx.device, ratio=0.45)
                    vtgt = torch.cat([vx[:, 0], vx[:, 1]], dim=1)
                    with torch.autocast("cuda", torch.bfloat16):
                        vp = recon_dec(*enc(vx * (1.0 - vm3d)))
                        vr.append(float(F.smooth_l1_loss(vp, vtgt, beta=0.2)))
            enc.train(); recon_dec.train()
            print(f"  [Pretrain384] step={step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) tr_rec={np.mean(acc_r):.4f} tr_lat={np.mean(acc_l):.4f} val_rec={np.mean(vr):.4f}", flush=True)
            acc_r.clear(); acc_l.clear()

    torch.save(enc.state_dict(), ckpt_path)
    return ckpt_path


# --- 5. Seamless Central-320 Moving-Window Logit Inference (stride=96, 4xTTA) ---
@torch.inference_mode()
def infer_seamless_384(model, ct_16hw, stride=96, batch_size=8, tta=4, device="cuda"):
    """Seamless central-320 Hann-window logit averaging (strictly zeroing outer 32px border)."""
    model.eval()
    _, h, w = ct_16hw.shape
    pad = 64
    ct_pad = np.pad(ct_16hw, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    hp, wp = ct_pad.shape[1], ct_pad.shape[2]
    ys = list(range(0, max(1, hp - 384 + 1), stride))
    if ys[-1] + 384 < hp: ys.append(hp - 384)
    xs = list(range(0, max(1, wp - 384 + 1), stride))
    if xs[-1] + 384 < wp: xs.append(wp - 384)

    win = np.zeros(384, dtype=np.float32)
    win[32:352] = np.hanning(320).astype(np.float32) + 1e-3
    win2d = torch.from_numpy(np.outer(win, win)).to(device)
    acc = torch.zeros((hp, wp), device=device, dtype=torch.float32)
    wgt = torch.zeros((hp, wp), device=device, dtype=torch.float32)

    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        bc = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 384, x : x + 384] for y, x in bc]).astype(np.float32)
        x_in = prepare_mad_dz_16(torch.from_numpy(arr).to(device))
        lg_acc = torch.zeros((len(bc), 384, 384), device=device, dtype=torch.float32)
        for krot in range(tta):
            xr = x_in.rot90(krot, (-2, -1)) if krot else x_in
            with torch.autocast("cuda", torch.bfloat16):
                lg = model(xr).float()
            if krot:
                lg = lg.rot90(-krot, (-2, -1))
            lg_acc += lg / float(tta)
        for (y, x), lg in zip(bc, lg_acc, strict=True):
            acc[y : y + 384, x : x + 384] += lg * win2d
            wgt[y : y + 384, x : x + 384] += win2d

    return (acc / wgt.clamp_min(1e-6))[pad : pad + h, pad : pad + w].cpu().numpy()


def eval_model_384(model, name, eval_841, eval_1447, nets_v1, nets_v3):
    p841, t841, viz_841 = [], [], []
    for ti, it in enumerate(eval_841):
        lg = infer_seamless_384(model, it["ct"], stride=96, batch_size=8, tta=4)
        m = it["mask"] > 0
        p841.append(lg[m]); t841.append(it["mask"][m] == 2)
        if ti < 6:
            viz_841.append((it["ct"][7], it["mask"], 1.0 / (1.0 + np.exp(-np.clip(lg, -12, 12)))))
    p841, t841 = np.concatenate(p841), np.concatenate(t841)
    res = {
        "PHerc0841": {"ap": float(average_precision_score(t841, p841)), "auc": float(roc_auc_score(t841, p841))},
    }
    viz_1447 = {}
    for w_item in eval_1447:
        lg = infer_seamless_384(model, w_item["ct"], stride=96, batch_size=8, tta=4)
        lg_r = infer_seamless_384(model, w_item["ct"][::-1].copy(), stride=128, batch_size=8, tta=1)
        prob = 1.0 / (1.0 + np.exp(-np.clip(lg, -12, 12)))
        m = w_item["mask"]
        entry = {
            "ap": float(average_precision_score(w_item["ink"][m], lg[m])),
            "auc": float(roc_auc_score(w_item["ink"][m], lg[m])),
            "rev_auc_null": float(roc_auc_score(w_item["ink"][m], lg_r[m])),
            "seam_ratio": seam_ratio(prob),
            "bare_mean_prob": float(prob[m & (~w_item["ink"])].mean()),
            "ink_mean_prob": float(prob[m & w_item["ink"]].mean()),
        }
        if w_item["name"] == "PHerc1447_w058":
            entry["letterseg_v1"] = letterseg_and_ocr(prob, m, nets_v1)
            entry["letterseg_v3"] = letterseg_and_ocr(prob, m, nets_v3)
        res[w_item["name"]] = entry
        viz_1447[w_item["name"]] = prob

    res["macro_ap"] = float(np.mean([res["PHerc0841"]["ap"], res["PHerc1447_w058"]["ap"], res["PHerc1447_w060"]["ap"]]))
    res["macro_auc"] = float(np.mean([res["PHerc0841"]["auc"], res["PHerc1447_w058"]["auc"], res["PHerc1447_w060"]["auc"]]))
    ocr1 = ", ".join(f"{d['char']}({d['cls_p']:.2f})" for d in res["PHerc1447_w058"]["letterseg_v1"]["ka_frame_ocr"][:3])
    ocr3 = ", ".join(f"{d['char']}({d['cls_p']:.2f})" for d in res["PHerc1447_w058"]["letterseg_v3"]["ka_frame_ocr"][:3])
    w58 = res["PHerc1447_w058"]
    print(
        f"  RESULT [{name:22s}] 841={res['PHerc0841']['ap']:.3f}/{res['PHerc0841']['auc']:.3f} | "
        f"w058={w58['ap']:.3f}/{w58['auc']:.3f} (rev={w58['rev_auc_null']:.2f}, bare_p={w58['bare_mean_prob']:.2f}, ink_p={w58['ink_mean_prob']:.2f}, seam={w58['seam_ratio']:.2f}x, LSv1={w58['letterseg_v1']['ls_mean']:+.3f} [{ocr1}], LSv3={w58['letterseg_v3']['ls_mean']:+.3f} [{ocr3}]) | "
        f"w060={res['PHerc1447_w060']['ap']:.3f}/{res['PHerc1447_w060']['auc']:.3f} | Macro={res['macro_ap']:.4f}/{res['macro_auc']:.4f}",
        flush=True,
    )
    return res, viz_1447, viz_841


def save_visual_letter_gallery(w058_item, w060_item, viz_maps_58, viz_maps_60, results, tag="final"):
    """Save crisp, human-readable side-by-side visual letter gallery on unseen PHerc1447 w058 & w060 (vs GT & argus-v3)."""
    # Extract exact argus-v3 aligned crop on w058 for honest visual reference
    ct_full = np.load(ROOT / "data/pherc1447_ymn_w058/ct96.npy", mmap_mode="r")
    msk_png = np.array(Image.open(ROOT / "data/pherc1447_labels/w058_mask.png"))
    if msk_png.ndim == 3: msk_png = msk_png[..., 0]
    msk96 = cv2.resize((msk_png > 127).astype(np.uint8), (ct_full.shape[1], ct_full.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ys_m, xs_m = np.nonzero(msk96)
    y0_c, x0_c = max(0, int(ys_m.min()) - 48), max(0, int(xs_m.min()) - 48)
    crop_meta = json.loads((ROOT / "data/pherc1447_ymn_w058/maps/crop.json").read_text())
    arg58 = np.load(ROOT / "data/pherc1447_ymn_w058/maps/argus.npy")

    # 1) Full-width central w058 gallery (multiple letters side-by-side!)
    m = w058_item["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 420), min(m.shape[0], cy + 420)
    x0, x1 = max(0, cx - 1050), min(m.shape[1], cx + 1050)
    ay0, ax0 = y0_c + y0 - crop_meta["origin"][0], x0_c + x0 - crop_meta["origin"][1]
    arg_wide = arg58[ay0 : ay0 + (y1 - y0), ax0 : ax0 + (x1 - x0)] if (ay0 >= 0 and ax0 >= 0) else np.zeros((y1 - y0, x1 - x0))

    rows = [
        ("Raw CT (unseen PHerc. 1447 w058 — ~2 cm wide strip)", w058_item["ct"][6, y0:y1, x0:x1], "gray", None),
        ("Ground-Truth Ink (unseen during training)", w058_item["ink"][y0:y1, x0:x1].astype(float), "gray", (0, 1)),
        ("Reference: argus-v3 (trained WITH PHerc. 1447)", arg_wide, "magma", (0, 1)),
    ]
    for k in viz_maps_58:
        r = results[k]["PHerc1447_w058"]
        rows.append((f"ZERO-SHOT {k} (384×384) | AP={r['ap']:.3f} AUC={r['auc']:.3f} (rev={r['rev_auc_null']:.2f}, bare_p={r['bare_mean_prob']:.2f})", viz_maps_58[k][y0:y1, x0:x1], "magma", (0, 1)))

    fig, axes = plt.subplots(len(rows), 1, figsize=(15, 3.8 * len(rows)), dpi=130, facecolor="white")
    for ax, (title, img, cm, cl) in zip(axes, rows):
        ax.imshow(img, cmap=cm, vmin=None if cl is None else cl[0], vmax=None if cl is None else cl[1])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    p1 = OUT / f"w058_wide_letters_{tag}.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)

    # 2) Close-up 1cm K A frame + w060 best letter crop!
    h, ww = w058_item["ct"].shape[1:]
    frames = [(y, x) for y in range(0, h - 1023, 384) for x in range(0, ww - 1023, 384) if w058_item["mask"][y : y + 1024, x : x + 1024].mean() >= 0.30]
    fy, fx = frames[5]
    ay_ka, ax_ka = y0_c + fy - crop_meta["origin"][0], x0_c + fx - crop_meta["origin"][1]
    arg_ka = arg58[ay_ka : ay_ka + 1024, ax_ka : ax_ka + 1024] if (ay_ka >= 0 and ax_ka >= 0) else np.zeros((1024, 1024))

    cols = [
        ("GT Ink (K A)", w058_item["ink"][fy : fy + 1024, fx : fx + 1024].astype(float), "gray", (0, 1)),
        ("argus-v3 (trained w/ 1447)", arg_ka, "magma", (0, 1)),
    ]
    for k in viz_maps_58:
        r = results[k]["PHerc1447_w058"]
        o3 = ", ".join(f"{d['char']}({d['cls_p']:.2f})" for d in r["letterseg_v3"]["ka_frame_ocr"][:2])
        cols.append((f"{k} (zero-shot)\nAP={r['ap']:.3f} AUC={r['auc']:.3f}\nLSv3 OCR: {o3}", viz_maps_58[k][fy : fy + 1024, fx : fx + 1024], "magma", (0, 1)))

    fig, axes = plt.subplots(1, len(cols), figsize=(4.8 * len(cols), 5.0), dpi=130, facecolor="white")
    for ax, (title, img, cm, cl) in zip(axes, cols):
        ax.imshow(img, cmap=cm, vmin=cl[0], vmax=cl[1])
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Close-Up 1 cm Unseen PHerc. 1447 w058 (K A Frame): Can You Read It Without Squinting?", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p2 = OUT / f"w058_ka_closeup_{tag}.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)

    ART_FIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p1, ART_FIG / p1.name)
    shutil.copy2(p2, ART_FIG / p2.name)
    print(f"Saved visual letter galleries: {p1.name}, {p2.name}", flush=True)


def train_arm_384(name, pretrain_ckpt, train_items, val_batches, eval_841, eval_1447, nets_v1, nets_v3, steps=6000, batch_size=8, grad_accum=2, lr=3e-4, device="cuda"):
    print(f"\n=== 384 ARM: {name} (pretrain={pretrain_ckpt is not None}, steps={steps}, eff_batch={batch_size*grad_accum}) ===", flush=True)
    init(31)
    model = ResUNet384Seg(bot_w=320, attn_layers=3).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params: {n_params/1e6:.2f}M", flush=True)

    if pretrain_ckpt is not None:
        model.encoder.load_state_dict(torch.load(pretrain_ckpt, map_location="cpu", weights_only=True))
        opt = torch.optim.AdamW(
            [{"params": model.encoder.parameters(), "lr": lr * 0.5}, {"params": model.decoder.parameters(), "lr": lr}],
            weight_decay=0.02,
            fused=True,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, fused=True)
    base_lrs = [g["lr"] for g in opt.param_groups]
    warmup = min(300, steps // 10)
    rng = np.random.default_rng(2026)

    t0 = time.monotonic()
    tr_acc, history = [], []
    best_val, best_step, best_state = float("inf"), 0, None

    for step in range(1, steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g, blr in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = blr * scale
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, lb = sample_batch_384(train_items, batch_size, rng, device, augment=True, bare_frac=0.20)
            with torch.autocast("cuda", torch.bfloat16):
                loss = central320_bce_dice(model(x), lb) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.detach())
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        tr_acc.append(step_loss)

        if step % 500 == 0 or step == steps:
            model.eval()
            tr_m = float(np.mean(tr_acc)); tr_acc.clear()
            with torch.inference_mode():
                vl = [float(central320_bce_dice(model(vx.cuda()), vlb.cuda())) for vx, vlb in val_batches]
            val_m = float(np.mean(vl))
            elapsed = time.monotonic() - t0
            history.append({"step": step, "sec": round(elapsed, 1), "train": tr_m, "donor_val": val_m})
            if val_m < best_val:
                best_val, best_step = val_m, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{name:22s}] step={step:4d}/{steps} ({elapsed:5.1f}s) tr={tr_m:.4f} val={val_m:.4f} (best={best_val:.4f}@{best_step})", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), OUT / f"{name}_best.pt")

    res, viz_1447, _ = eval_model_384(model, name, eval_841, eval_1447, nets_v1, nets_v3)
    res["params"] = n_params
    res["best_step"] = best_step
    res["best_donor_val"] = best_val
    res["history"] = history
    return res, viz_1447


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--pretrain-steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    print("Loading ALL 2,133 donor tiles (mixed + pure bare-papyrus) & unseen eval scrolls...", flush=True)
    all_donors = load_all_donor_tiles_with_bare(TRAIN_SCROLLS)
    train_items, val_items = split_train_val_tiles(all_donors, val_frac=0.12)
    print(f"Split: train={len(train_items)} tiles ({sum(it['is_bare'] for it in train_items)} pure-bare), val={len(val_items)} tiles", flush=True)

    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_winding("w058"), load_pherc1447_winding("w060")]
    nets_v1 = {f: LSM.load(f) for f in ("foldA", "foldB")}
    nets_v3 = {f: LSM.load(f"{f}_v3") for f in ("foldA", "foldB")}

    rng_v = np.random.default_rng(9991)
    val_batches = [tuple(t.cpu() for t in sample_batch_384(val_items, args.batch, rng_v, "cuda", augment=False, bare_frac=0.0)) for _ in range(16)]

    results, viz_58, viz_60 = {}, {}, {}

    # Arm 1: 384x384 from scratch (fast visual proof first!)
    r1, v1 = train_arm_384("resunet384_scratch", None, train_items, val_batches, eval_841, eval_1447, nets_v1, nets_v3, steps=args.steps, batch_size=args.batch, grad_accum=args.accum)
    results["resunet384_scratch"] = r1
    viz_58["resunet384_scratch"] = v1["PHerc1447_w058"]
    viz_60["resunet384_scratch"] = v1["PHerc1447_w060"]
    write_json(OUT / "results_384.json", results)
    save_visual_letter_gallery(eval_1447[0], eval_1447[1], viz_58, viz_60, results, tag="arm1")

    # Arm 2: 384x384 with 3D SSL pretraining
    enc_ckpt = pretrain_384(steps=args.pretrain_steps, batch_size=args.batch, grad_accum=args.accum)
    r2, v2 = train_arm_384("resunet384_pretrained", enc_ckpt, train_items, val_batches, eval_841, eval_1447, nets_v1, nets_v3, steps=args.steps, batch_size=args.batch, grad_accum=args.accum)
    results["resunet384_pretrained"] = r2
    viz_58["resunet384_pretrained"] = v2["PHerc1447_w058"]
    viz_60["resunet384_pretrained"] = v2["PHerc1447_w060"]
    write_json(OUT / "results_384.json", results)
    save_visual_letter_gallery(eval_1447[0], eval_1447[1], viz_58, viz_60, results, tag="final")
    print(f"\nALL 384x384 WHOLE-LETTER EXPERIMENTS COMPLETE! Saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
