"""Phase 2 (v3 Combined): Shift-invariant [cal, dz] inputs + Air-Void/Fracture negative mining +
Pretrained Pure-ResUNet vs Pretrained RoPE-SwiGLU A/B + Pretrained Scaled 19.0M + Seamless stride=32 Inference."""

import argparse
import copy
import json
import math
import shutil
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

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

import a1447_lib as LIB
import letterseg as LSM
import pages as PG
from plane_scale_train import write_json
from plane_ssl import init
from repro_seamless_eval import letterseg_and_ocr, seam_ratio
from resunet_pretrain_and_scale import (
    ResUNetHybridDecoder,
    ResUNetHybridEncoder,
    ResUNetHybridSeg,
    Unlabeled128Bank,
)
from wide_dense_adapt import load_pherc1447_winding, load_supervised_studio_tiles
from wide_dense_converge import split_train_val_tiles
from wide_dense_pretrain import TRAIN_SCROLLS

OUT = ROOT / "outputs/foundation/resunet_v3_combined"
ART_FIG = Path("/home/lucaswiman/.gemini/antigravity-cli/brain/2f124006-2c4d-4d35-8161-3438144e3d8e/figures")
SC1451 = ROOT / "data/pherc1451_scan"


# --- Fix #1: 100% Shift-Invariant Surface-Anchored 2-Channel Input [cal, dz] ---
def prepare_shift_invariant_16(raw_chw, q10, iqr):
    """Build (..., 2, 16, H, W) tensor with ZERO per-tile mean/std dependence:
    Ch 0: surface-anchored robust intensity ((raw - q10) / iqr)
    Ch 1: local through-plane signed z-gradient ((raw[z+1] - raw[z-1]) / (2 * iqr))
    Every voxel gets identical input values across all overlapping sliding windows!
    """
    cal = ((raw_chw - q10) / iqr).clamp(-3.0, 5.0)
    # Central difference along depth axis (-3), replicate-padded at boundaries z=0 and z=15
    z_first = raw_chw[..., :1, :, :]
    z_last = raw_chw[..., -1:, :, :]
    padded = torch.cat((z_first, raw_chw, z_last), dim=-3)
    dz = ((padded[..., 2:, :, :] - padded[..., :-2, :, :]) / (2.0 * iqr)).clamp(-3.0, 3.0)
    return torch.stack((cal, dz), dim=-4)


# --- Safe Loss Supporting Void-Only Negative Crops (BCE on all valid, Dice only on positive-bearing crops) ---
def central96_bce_dice_safe(logits, labels):
    """Central-96 masked 0.5*BCE + 0.5*SoftDice; void-only crops (no positives) contribute BCE only."""
    lg = logits[:, 16:112, 16:112]
    lb = labels[:, 16:112, 16:112]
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
        return 0.5 * bce + 0.5 * dice
    return bce


# --- Pretraining Bank Wrapper Returning Shift-Invariant [cal, dz] ---
class ShiftInvariantBank(Unlabeled128Bank):
    """Same 21 unlabeled raw CT scrolls (excl. 0841/1447/1451) + unlabeled donor surfaces,
    returning 100% shift-invariant [cal, dz] slabs + raw slabs for real air-void negative mining."""

    @torch.no_grad()
    def sample_raw_and_calib(self, n_surf, n_cart, valid, rng, jitter=False):
        raws, q10_list, iqr_list = [], [], []
        if n_surf > 0:
            pool = self.surf_tiles[int(valid)]
            raw184 = np.empty((n_surf, 16, 184, 184), dtype=np.uint8)
            q10s = np.empty((n_surf, 1, 1, 1), dtype=np.float32)
            iqrs = np.empty((n_surf, 1, 1, 1), dtype=np.float32)
            for i in range(n_surf):
                tile, q10, iqr = pool[int(rng.integers(len(pool)))]
                y0, x0 = int(rng.integers(0, 512 - 184 + 1)), int(rng.integers(0, 512 - 184 + 1))
                raw184[i] = tile[:, y0 : y0 + 184, x0 : x0 + 184]
                q10s[i, 0, 0, 0], iqrs[i, 0, 0, 0] = q10, iqr
            ct_t = torch.from_numpy(raw184).to(self.device, dtype=torch.float32)
            angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=n_surf), device=self.device, dtype=torch.float32)
            fh = torch.as_tensor(rng.random(n_surf) < 0.5, device=self.device)
            fv = torch.as_tensor(rng.random(n_surf) < 0.5, device=self.device)
            scale = 128.0 / 184.0
            c, s = torch.cos(angles) * scale, torch.sin(angles) * scale
            sx, sy = torch.where(fh, -1.0, 1.0), torch.where(fv, -1.0, 1.0)
            theta = torch.zeros(n_surf, 2, 3, device=self.device)
            theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c * sx, -s * sy, s * sx, c * sy
            grid = F.affine_grid(theta, (n_surf, 1, 128, 128), align_corners=False)
            raw_s = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
            raws.append(raw_s)
            q10_list.append(torch.from_numpy(q10s).to(self.device))
            iqr_list.append(torch.from_numpy(iqrs).to(self.device))

        if n_cart > 0:
            scrolls = self.cart_by_scroll[int(valid)]
            raw_c = torch.empty((n_cart, 16, 128, 128), device=self.device, dtype=torch.float32)
            q10_c = torch.empty((n_cart, 1, 1, 1), device=self.device)
            iqr_c = torch.empty((n_cart, 1, 1, 1), device=self.device)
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
                norm_xyz = (2.0 * xyz / torch.from_numpy(sh - 1.0).to(self.device)[None] - 1.0).reshape(1, 16, 128, 128, 3)
                v_gpu = torch.from_numpy(vol).to(self.device, dtype=torch.float32)[None, None]
                raw_c[i] = F.grid_sample(v_gpu, norm_xyz, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
                q10_c[i, 0, 0, 0], iqr_c[i, 0, 0, 0] = self.cart_q10[ci], self.cart_iqr[ci]
            raws.append(raw_c)
            q10_list.append(q10_c)
            iqr_list.append(iqr_c)

        raw = torch.cat(raws, dim=0)
        q10 = torch.cat(q10_list, dim=0)
        iqr = torch.cat(iqr_list, dim=0)
        if jitter:
            gain = torch.as_tensor(rng.uniform(0.85, 1.15, size=(len(raw), 1, 1, 1)), device=self.device, dtype=torch.float32)
            bias = torch.as_tensor(rng.uniform(-10.0, 10.0, size=(len(raw), 1, 1, 1)), device=self.device, dtype=torch.float32)
            raw = (raw * gain + bias).clamp(0.0, 255.0)
        return raw, q10, iqr

    @torch.no_grad()
    def sample_pretrain_batch(self, batch_size, valid, rng):
        n_surf = batch_size // 2
        n_cart = batch_size - n_surf
        raw, q10, iqr = self.sample_raw_and_calib(n_surf, n_cart, valid, rng, jitter=(not valid))
        return prepare_shift_invariant_16(raw, q10, iqr)


def mask_3d_blocks(b, device, ratio=0.45):
    m16 = torch.zeros(b, 1, 16, 16, dtype=torch.bool, device=device)
    yy = torch.arange(16, device=device)[None, :, None]
    xx = torch.arange(16, device=device)[None, None, :]
    target = int(round(256 * ratio))
    for _ in range(16):
        bh = torch.randint(2, 5, (b,), device=device)
        bw = torch.randint(2, 5, (b,), device=device)
        y0 = (torch.rand(b, device=device) * (16 - bh + 1)).long()
        x0 = (torch.rand(b, device=device) * (16 - bw + 1)).long()
        box = (yy >= y0[:, None, None]) & (yy < (y0 + bh)[:, None, None]) & (xx >= x0[:, None, None]) & (xx < (x0 + bw)[:, None, None])
        need = m16.flatten(1).sum(1) < target
        m16 = torch.where(need[:, None, None, None], m16 | box[:, None], m16)
    m128 = F.interpolate(m16.float(), size=(128, 128), mode="nearest")
    dz = (torch.rand(b, 16, 1, 1, device=device) < 0.15).float()
    mask_3d = torch.clamp(m128.unsqueeze(1) + dz.unsqueeze(1), 0.0, 1.0)
    return m16.float(), mask_3d


def pretrain_encoder_v3(tag, bank, val_batches, ch, bot_w, use_attn, steps=5000, batch_size=16, lr=5e-4, seed=31):
    ckpt_path = OUT / f"{tag}_enc_{steps}.pt"
    hist_path = OUT / f"{tag}_pretrain_hist.json"
    if ckpt_path.exists():
        print(f"Reusing existing pretrained encoder: {ckpt_path}", flush=True)
        return ckpt_path

    print(f"\n=== PRETRAIN [{tag}] ch={ch} bot_w={bot_w} attn={use_attn} steps={steps} ===", flush=True)
    init(seed)
    enc = ResUNetHybridEncoder(ch=ch, bot_w=bot_w, use_attn=use_attn).cuda()
    ema_enc = copy.deepcopy(enc).eval().requires_grad_(False)
    # Reconstruct all 16 calibrated intensity slices + all 16 signed depth-gradient slices = 32 ch
    recon_dec = ResUNetHybridDecoder(ch=ch, bot_w=bot_w, out_ch=32).cuda()
    lat_pred = nn.Sequential(nn.Conv2d(bot_w, bot_w, 1), nn.GELU(), nn.Conv2d(bot_w, bot_w, 1)).cuda()

    params = list(enc.parameters()) + list(recon_dec.parameters()) + list(lat_pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.02, fused=True)
    warmup = 400
    rng = np.random.default_rng(seed)

    t0 = time.monotonic()
    history, acc_r, acc_l = [], [], []
    for step in range(1, steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        opt.param_groups[0]["lr"] = lr * scale

        x_clean = bank.sample_pretrain_batch(batch_size, False, rng)  # (B, 2, 16, 128, 128)
        m16, m3d = mask_3d_blocks(batch_size, x_clean.device, ratio=0.45)
        x_masked = x_clean * (1.0 - m3d) + 0.08 * torch.randn_like(x_clean)
        tgt32 = torch.cat([x_clean[:, 0], x_clean[:, 1]], dim=1)  # (B, 32, 128, 128)

        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            _, _, _, t_bot = ema_enc(x_clean)
            t_bot = F.layer_norm(t_bot.float(), (t_bot.shape[1], t_bot.shape[2], t_bot.shape[3]))

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            s0, s1, s2, u3 = enc(x_masked)
            pred32 = recon_dec(s0, s1, s2, u3)
            err = F.smooth_l1_loss(pred32, tgt32, beta=0.2, reduction="none")
            m32 = torch.cat([m3d[:, 0], m3d[:, 0]], dim=1)
            l_mask = (err * m32).sum() / m32.sum().clamp_min(1.0)
            l_vis = (err * (1.0 - m32)).sum() / (1.0 - m32).sum().clamp_min(1.0)
            loss_rec = 0.80 * l_mask + 0.20 * l_vis

            p_bot = lat_pred(u3).float()
            p_bot = F.layer_norm(p_bot, (p_bot.shape[1], p_bot.shape[2], p_bot.shape[3]))
            l_lat = (F.smooth_l1_loss(p_bot, t_bot, beta=0.2, reduction="none") * m16).sum() / (m16.sum().clamp_min(1.0) * float(bot_w))
            loss = loss_rec + 0.5 * l_lat

        loss.backward()
        nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()

        mom = 0.996
        with torch.no_grad():
            for pe, ps in zip(ema_enc.parameters(), enc.parameters(), strict=True):
                pe.data.mul_(mom).add_(ps.data, alpha=1.0 - mom)

        acc_r.append(float(loss_rec.detach()))
        acc_l.append(float(l_lat.detach()))

        if step % 1000 == 0 or step == 500 or step == steps:
            enc.eval(); recon_dec.eval()
            vr = []
            with torch.inference_mode():
                for vx in val_batches:
                    vx = vx.cuda()
                    _, vm3d = mask_3d_blocks(len(vx), vx.device, ratio=0.45)
                    vtgt = torch.cat([vx[:, 0], vx[:, 1]], dim=1)
                    with torch.autocast("cuda", torch.bfloat16):
                        vp = recon_dec(*enc(vx * (1.0 - vm3d)))
                        vr.append(float(F.smooth_l1_loss(vp, vtgt, beta=0.2)))
            enc.train(); recon_dec.train()
            row = {"step": step, "sec": round(time.monotonic() - t0, 1), "tr_rec": float(np.mean(acc_r)), "tr_lat": float(np.mean(acc_l)), "val_rec": float(np.mean(vr))}
            history.append(row)
            acc_r.clear(); acc_l.clear()
            print(f"  [Pretrain {tag:14s}] step={step:5d}/{steps} ({row['sec']:5.1f}s) tr_rec={row['tr_rec']:.4f} tr_lat={row['tr_lat']:.4f} val_rec={row['val_rec']:.4f}", flush=True)

    torch.save(enc.state_dict(), ckpt_path)
    write_json(hist_path, history)
    return ckpt_path


# --- Fix #3: Supervised Batch Sampler with Shift-Invariant [cal, dz] + Void/Fracture Negative Mining ---
def apply_synthetic_void_fracture(ct128, lb128, rng, prob=0.20):
    """Carve realistic dark air-void / delamination cracks into ~20% of donor crops (void + 2px rim -> bare=1)."""
    device = ct128.device
    b = len(ct128)
    yy = torch.linspace(-1.0, 1.0, 128, device=device)[:, None]
    xx = torch.linspace(-1.0, 1.0, 128, device=device)[None, :]
    for i in range(b):
        if rng.random() >= prob:
            continue
        # Union of 1-2 rotated elongated ellipses (mimicking cracks/delaminations on PHerc. 1451)
        mask = torch.zeros((128, 128), device=device, dtype=torch.float32)
        for _ in range(int(rng.integers(1, 3))):
            cy, cx = float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-0.7, 0.7))
            ry, rx = float(rng.uniform(0.08, 0.45)), float(rng.uniform(0.08, 0.45))
            ang = float(rng.uniform(0, math.pi))
            ca, sa = math.cos(ang), math.sin(ang)
            dy, dx = yy - cy, xx - cx
            u = (dx * ca + dy * sa) / rx
            v = (-dx * sa + dy * ca) / ry
            d2 = u * u + v * v
            # Smooth 2px fracture transition wall
            ell = torch.clamp((1.15 - d2) / 0.25, 0.0, 1.0)
            mask = torch.maximum(mask, ell)
        air_val = float(rng.uniform(26.0, 42.0))
        air_vol = air_val + torch.randn((16, 128, 128), device=device) * 3.0
        ct128[i] = ct128[i] * (1.0 - mask[None]) + air_vol * mask[None]
        # Inside void + fracture rim (mask > 0.35): unambiguously non-ink (1)
        lb128[i] = torch.where(mask > 0.35, torch.ones_like(lb128[i]), lb128[i])
    return ct128, lb128


def sample_batch_v3(train_items, bank, batch_size, rng, device, augment=True, n_real_void=2):
    """Balanced donor batch + synthetic void-fracture aug + real unlabeled raw-CT air-void negative pixels."""
    n_donor = batch_size - n_real_void if (augment and bank is not None and n_real_void > 0) else batch_size
    by_scroll = {}
    for idx, it in enumerate(train_items):
        by_scroll.setdefault(it["scroll"], []).append(idx)
    scroll_names = sorted(by_scroll)

    raw184 = np.empty((n_donor, 16, 184, 184), dtype=np.uint8)
    lab184 = np.empty((n_donor, 1, 184, 184), dtype=np.float32)
    q10s = np.empty((n_donor, 1, 1, 1), dtype=np.float32)
    iqrs = np.empty((n_donor, 1, 1, 1), dtype=np.float32)

    for i in range(n_donor):
        sc = scroll_names[i % len(scroll_names)]
        it = train_items[by_scroll[sc][int(rng.integers(len(by_scroll[sc])))]]
        cy, cx = it["anchors"][int(rng.integers(len(it["anchors"])))]
        cy = int(np.clip(cy + rng.integers(-24, 25), 92, 512 - 92))
        cx = int(np.clip(cx + rng.integers(-24, 25), 92, 512 - 92))
        raw184[i] = it["ct"][:, cy - 92 : cy + 92, cx - 92 : cx + 92]
        lab184[i, 0] = it["mask"][cy - 92 : cy + 92, cx - 92 : cx + 92]
        q10s[i, 0, 0, 0], iqrs[i, 0, 0, 0] = it["q10"], it["iqr"]

    ct_t = torch.from_numpy(raw184).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab184).to(device, dtype=torch.float32)
    q10_t, iqr_t = torch.from_numpy(q10s).to(device), torch.from_numpy(iqrs).to(device)

    if augment:
        angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=n_donor), device=device, dtype=torch.float32)
        fh = torch.as_tensor(rng.random(n_donor) < 0.5, device=device)
        fv = torch.as_tensor(rng.random(n_donor) < 0.5, device=device)
    else:
        angles = torch.zeros(n_donor, device=device)
        fh = torch.zeros(n_donor, device=device, dtype=torch.bool)
        fv = torch.zeros(n_donor, device=device, dtype=torch.bool)

    scale = 128.0 / 184.0
    c, s = torch.cos(angles) * scale, torch.sin(angles) * scale
    sx, sy = torch.where(fh, -1.0, 1.0), torch.where(fv, -1.0, 1.0)
    theta = torch.zeros(n_donor, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c * sx, -s * sy, s * sx, c * sy
    grid = F.affine_grid(theta, (n_donor, 1, 128, 128), align_corners=False)

    ct128 = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    lb128 = F.grid_sample(lb_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()

    if augment:
        shifts = rng.integers(-2, 3, size=n_donor)
        zb = torch.arange(16, device=device)
        for i, sh in enumerate(shifts):
            if sh != 0:
                ct128[i] = ct128[i, (zb + int(sh)).clamp(0, 15)]
        ct128, lb128 = apply_synthetic_void_fracture(ct128, lb128, rng, prob=0.20)
        gain = torch.as_tensor(rng.uniform(0.80, 1.20, size=(n_donor, 1, 1, 1)), device=device, dtype=torch.float32)
        bias = torch.as_tensor(rng.uniform(-14.0, 14.0, size=(n_donor, 1, 1, 1)), device=device, dtype=torch.float32)
        ct128 = (ct128 * gain + bias + torch.randn_like(ct128) * 3.0).clamp(0.0, 255.0)

    x_donor = prepare_shift_invariant_16(ct128, q10_t, iqr_t)

    # Real unlabeled raw-CT air-void negative pixels (strictly void pixels < 44; intact papyrus = 0 ignore!)
    if n_donor < batch_size:
        n_v = batch_size - n_donor
        raw_v, q10_v, iqr_v = bank.sample_raw_and_calib(0, n_v, False, rng, jitter=True)
        # Unambiguous air/delamination gaps: central-8 mean < 44 AND cal < 0.05 -> label=1 (bare/non-ink); intact -> 0 (ignore)
        x_v = prepare_shift_invariant_16(raw_v, q10_v, iqr_v)
        mid_raw = raw_v[:, 4:12].mean(1)
        mid_cal = x_v[:, 0, 4:12].mean(1)
        is_void = (mid_raw < 44.0) & (mid_cal < 0.05)
        lb_v = torch.where(is_void, torch.ones((n_v, 128, 128), device=device, dtype=torch.long), torch.zeros((n_v, 128, 128), device=device, dtype=torch.long))
        return torch.cat((x_donor, x_v), dim=0), torch.cat((lb128, lb_v), dim=0)

    return x_donor, lb128


# --- Fix #2: Seamless Central-Window Logit Averaging (supports 128x128 AND resolution-agnostic 256x256 RoPE!) ---
@torch.inference_mode()
def infer_seamless_v3(model, ct_16hw, q10, iqr, win_size=128, stride=32, border=16, batch_size=64, tta=4, device="cuda"):
    """Seamless moving-window logit averaging strictly over the supervised central region [border : win_size-border]."""
    model.eval()
    _, h, w = ct_16hw.shape
    pad = border * 2
    ct_pad = np.pad(ct_16hw, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    hp, wp = ct_pad.shape[1], ct_pad.shape[2]
    ys = list(range(0, max(1, hp - win_size + 1), stride))
    if ys[-1] + win_size < hp:
        ys.append(hp - win_size)
    xs = list(range(0, max(1, wp - win_size + 1), stride))
    if xs[-1] + win_size < wp:
        xs.append(wp - win_size)

    inner = win_size - 2 * border
    win = np.zeros(win_size, dtype=np.float32)
    win[border : win_size - border] = np.hanning(inner).astype(np.float32) + 1e-3
    win2d = torch.from_numpy(np.outer(win, win)).to(device)
    acc = torch.zeros((hp, wp), device=device, dtype=torch.float32)
    wgt = torch.zeros((hp, wp), device=device, dtype=torch.float32)

    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        bc = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + win_size, x : x + win_size] for y, x in bc]).astype(np.float32)
        t = torch.from_numpy(arr).to(device)
        x_in = prepare_shift_invariant_16(t, q10, iqr)
        lg_acc = torch.zeros((len(bc), win_size, win_size), device=device, dtype=torch.float32)
        for krot in range(tta):
            xr = x_in.rot90(krot, (-2, -1)) if krot else x_in
            with torch.autocast("cuda", torch.bfloat16):
                lg = model(xr).float()
            if krot:
                lg = lg.rot90(-krot, (-2, -1))
            lg_acc += lg / float(tta)
        for (y, x), lg in zip(bc, lg_acc, strict=True):
            acc[y : y + win_size, x : x + win_size] += lg * win2d
            wgt[y : y + win_size, x : x + win_size] += win2d

    logits = (acc / wgt.clamp_min(1e-6))[pad : pad + h, pad : pad + w]
    return logits.cpu().numpy()


def train_and_eval_v3(name, ch, bot_w, use_attn, pretrain_ckpt, train_items, bank, val_batches, eval_841, eval_1447, nets, steps, batch_size=16, lr=3e-4, device="cuda"):
    ckpt_out = OUT / f"{name}_best.pt"
    print(f"\n=== V3 ARM: {name} (ch={ch}, bot_w={bot_w}, attn={use_attn}, pretrain={pretrain_ckpt is not None}, steps={steps}) ===", flush=True)
    init(31)
    model = ResUNetHybridSeg(ch=ch, bot_w=bot_w, use_attn=use_attn).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if ckpt_out.exists():
        print(f"  Reusing existing trained checkpoint {ckpt_out}", flush=True)
        model.load_state_dict(torch.load(ckpt_out, map_location="cpu", weights_only=True))
        best_step, best_val, history = -1, -1.0, []
    else:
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
        warmup = min(400, steps // 10)
        rng = np.random.default_rng(2026)

        t0 = time.monotonic()
        tr_acc, history = [], []
        best_val, best_step, best_state = float("inf"), 0, None

        for step in range(1, steps + 1):
            scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            for g, blr in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = blr * scale
            model.train()
            x, lb = sample_batch_v3(train_items, bank, batch_size, rng, device, augment=True, n_real_void=2)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss = central96_bce_dice_safe(model(x), lb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_acc.append(float(loss.detach()))

            if step % 1000 == 0 or step == steps:
                model.eval()
                tr_m = float(np.mean(tr_acc)); tr_acc.clear()
                with torch.inference_mode():
                    vl = [float(central96_bce_dice_safe(model(vx.cuda()), vlb.cuda())) for vx, vlb in val_batches]
                val_m = float(np.mean(vl))
                elapsed = time.monotonic() - t0
                history.append({"step": step, "sec": round(elapsed, 1), "train": tr_m, "donor_val": val_m})
                if val_m < best_val:
                    best_val, best_step = val_m, step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [{name:28s}] step={step:5d}/{steps} ({elapsed:5.1f}s) tr={tr_m:.4f} val={val_m:.4f} (best={best_val:.4f}@{best_step})", flush=True)

        if best_state is not None:
            model.load_state_dict(best_state)
        torch.save(model.state_dict(), ckpt_out)

    # Strict zero-shot evaluation under seamless stride=32 central-96 logit averaging + 4xTTA
    p841, t841 = [], []
    for it in eval_841:
        lg = infer_seamless_v3(model, it["ct"], it["q10"], it["iqr"], win_size=128, stride=32, tta=4)
        m = it["mask"] > 0
        p841.append(lg[m]); t841.append(it["mask"][m] == 2)
    p841, t841 = np.concatenate(p841), np.concatenate(t841)
    res = {
        "params": n_params,
        "best_step": best_step,
        "best_donor_val": best_val,
        "history": history,
        "PHerc0841": {"ap": float(average_precision_score(t841, p841)), "auc": float(roc_auc_score(t841, p841))},
    }
    viz_w058 = None
    for w_item in eval_1447:
        lg = infer_seamless_v3(model, w_item["ct"], w_item["q10"], w_item["iqr"], win_size=128, stride=32, tta=4)
        lg_r = infer_seamless_v3(model, w_item["ct"][::-1].copy(), w_item["q10"], w_item["iqr"], win_size=128, stride=64, tta=1)
        prob = 1.0 / (1.0 + np.exp(-np.clip(lg, -12, 12)))
        m = w_item["mask"]
        entry = {
            "ap": float(average_precision_score(w_item["ink"][m], lg[m])),
            "auc": float(roc_auc_score(w_item["ink"][m], lg[m])),
            "rev_auc_null": float(roc_auc_score(w_item["ink"][m], lg_r[m])),
            "seam_ratio": seam_ratio(prob),
        }
        if w_item["name"] == "PHerc1447_w058":
            entry["letterseg"] = letterseg_and_ocr(prob, m, nets)
            viz_w058 = prob
            # Also test 256x256 resolution-agnostic inference window!
            lg256 = infer_seamless_v3(model, w_item["ct"], w_item["q10"], w_item["iqr"], win_size=256, stride=64, border=24, batch_size=16, tta=4)
            prob256 = 1.0 / (1.0 + np.exp(-np.clip(lg256, -12, 12)))
            entry["win256_ap"] = float(average_precision_score(w_item["ink"][m], lg256[m]))
            entry["win256_auc"] = float(roc_auc_score(w_item["ink"][m], lg256[m]))
            entry["win256_seam"] = seam_ratio(prob256)
        res[w_item["name"]] = entry

    res["macro_ap"] = float(np.mean([res["PHerc0841"]["ap"], res["PHerc1447_w058"]["ap"], res["PHerc1447_w060"]["ap"]]))
    res["macro_auc"] = float(np.mean([res["PHerc0841"]["auc"], res["PHerc1447_w058"]["auc"], res["PHerc1447_w060"]["auc"]]))
    ocr_str = ", ".join(f"{d['char']}({d['cls_p']:.2f})" for d in res["PHerc1447_w058"]["letterseg"]["ka_frame_ocr"][:3])
    print(
        f"  RESULT [{name:28s}] {n_params/1e6:4.1f}M @{best_step:5d} | "
        f"841={res['PHerc0841']['ap']:.3f}/{res['PHerc0841']['auc']:.3f} | "
        f"w058={res['PHerc1447_w058']['ap']:.3f}/{res['PHerc1447_w058']['auc']:.3f} (rev={res['PHerc1447_w058']['rev_auc_null']:.2f}, win256={res['PHerc1447_w058']['win256_ap']:.3f}/{res['PHerc1447_w058']['win256_auc']:.3f}, ls={res['PHerc1447_w058']['letterseg']['ls_mean']:+.3f}, OCR={ocr_str}) | "
        f"w060={res['PHerc1447_w060']['ap']:.3f}/{res['PHerc1447_w060']['auc']:.3f} | Macro={res['macro_ap']:.4f}/{res['macro_auc']:.4f}",
        flush=True,
    )
    return res, viz_w058, model


def verify_pherc1451_void_fix(best_model, best_name, nets, device="cuda"):
    """Verify whether void/fracture false positives dropped on unread PHerc. 1451 at seamless stride=32."""
    print(f"\n=== PHerc. 1451 Unread-Scroll Verification with {best_name} (seamless stride=32) ===", flush=True)
    out_1451 = {}
    crops = {}
    for unit in ("w1451_11", "t3h_00", "t3yb_12"):
        slab = np.load(SC1451 / f"{unit}_slab.npy", mmap_mode="r")
        valid = np.load(SC1451 / f"{unit}_valid.npy")
        off = json.loads((SC1451 / f"{unit}_offsets.json").read_text())
        i0s, kc = off["i0"], off["k_centre"]
        j0 = int(np.argmin(np.abs(np.array(kc))))
        i0_0 = i0s[j0]
        mid_k = slab.shape[0] // 2
        sub = slab[mid_k - 8 : mid_k + 8, ::4, ::4][:, valid[::4, ::4]].astype(np.float32)
        q10, q90 = np.quantile(sub, [0.10, 0.90])
        iqr = max(float(q90 - q10), 15.0)
        ct16 = np.ascontiguousarray(slab[i0_0 : i0_0 + 16])

        lg_up = infer_seamless_v3(best_model, ct16, q10, iqr, win_size=128, stride=32, tta=2, device=device)
        lg_dn = infer_seamless_v3(best_model, ct16[::-1].copy(), q10, iqr, win_size=128, stride=32, tta=2, device=device)
        p_up = (1.0 / (1.0 + np.exp(-np.clip(lg_up, -12, 12)))) * valid
        p_dn = (1.0 / (1.0 + np.exp(-np.clip(lg_dn, -12, 12)))) * valid

        # Measure ink false-positive rate specifically inside air voids (mid CT < 42) vs intact papyrus (mid CT >= 70)
        mid_ct = ct16[4:12].mean(0)
        void_m = valid & (mid_ct < 42.0)
        intact_m = valid & (mid_ct >= 70.0)

        h, w = valid.shape
        frames = [(y, x) for y in range(0, h - 1023, 512) for x in range(0, w - 1023, 512) if valid[y : y + 1024, x : x + 1024].mean() >= 0.90]
        Tu = torch.from_numpy(p_up.astype(np.float32)).to(device)
        Td = torch.from_numpy(p_dn.astype(np.float32)).to(device)
        s_up = [0.5 * (LIB.lscore(nets["foldA"], Tu[y : y + 1024, x : x + 1024], nshuf=4) + LIB.lscore(nets["foldA"], Tu[y : y + 1024, x : x + 1024].flip(1), nshuf=4)) for y, x in frames]
        s_dn = [0.5 * (LIB.lscore(nets["foldA"], Td[y : y + 1024, x : x + 1024], nshuf=4) + LIB.lscore(nets["foldA"], Td[y : y + 1024, x : x + 1024].flip(1), nshuf=4)) for y, x in frames]

        out_1451[unit] = {
            "offset_um": float(kc[j0] * 9.6),
            "ink_share_up": float((p_up[valid] > 0.5).mean()),
            "ink_share_dn": float((p_dn[valid] > 0.5).mean()),
            "void_fp_rate_up": float((p_up[void_m] > 0.5).mean()) if void_m.any() else 0.0,
            "void_mean_prob_up": float(p_up[void_m].mean()) if void_m.any() else 0.0,
            "intact_ink_rate_up": float((p_up[intact_m] > 0.5).mean()) if intact_m.any() else 0.0,
            "ls_up_mean": float(np.mean(s_up)),
            "ls_up_max": float(np.max(s_up)),
            "ls_dn_mean": float(np.mean(s_dn)),
            "ls_dn_max": float(np.max(s_dn)),
        }
        bi = int(np.argmax(s_up)) if max(s_up) >= max(s_dn) else int(np.argmax(s_dn))
        fy, fx = frames[bi]
        crops[unit] = {
            "ct": ct16[7, fy : fy + 1024, fx : fx + 1024],
            "up": p_up[fy : fy + 1024, fx : fx + 1024],
            "dn": p_dn[fy : fy + 1024, fx : fx + 1024],
            "ls_up": float(s_up[bi]),
            "ls_dn": float(s_dn[bi]),
        }
        r = out_1451[unit]
        print(
            f"  [1451 {unit:8s}] ink_up={r['ink_share_up']:.3f} | void_FP(CT<42)={r['void_fp_rate_up']:.3f} (mean_p={r['void_mean_prob_up']:.3f}) | "
            f"intact_ink={r['intact_ink_rate_up']:.3f} | LS_up={r['ls_up_mean']:+.3f} (max={r['ls_up_max']:+.3f}) LS_dn={r['ls_dn_mean']:+.3f}",
            flush=True,
        )
    return out_1451, crops


def plot_v3_figures(repro, v3_res, w058_item, viz_maps, crops_1451, best_name):
    # Figure 1: Full apples-to-apples comparison (Previous Round Seamless vs V3 Combined Arms)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), facecolor="white", dpi=130)
    entries = [
        ("prev: pure_resunet\n(scratch, 12.5M)", repro["scratch_pure_resunet_100pct"]),
        ("prev: rope_base\n(scratch, 11.2M)", repro["scratch_base_100pct"]),
        ("prev: rope_base\n(pretr, 11.2M)", repro["pretrained_base_100pct"]),
        ("prev: rope_scaled\n(scratch, 19.0M)", repro["scratch_scaled_100pct"]),
        ("v3: rope_base\n(scratch, 11.2M)", v3_res["v3_scratch_rope_base"]),
        ("v3: pure_resunet\n(pretr, 12.5M)", v3_res["v3_pretrained_pure_resunet"]),
        ("v3: rope_base\n(pretr, 11.2M)", v3_res["v3_pretrained_rope_base"]),
        ("v3: rope_scaled\n(pretr, 19.0M)", v3_res["v3_pretrained_rope_scaled"]),
    ]
    labels = [e[0] for e in entries]
    x = np.arange(len(entries))
    w = 0.25
    for i, (key, lbl, col) in enumerate([("PHerc0841", "PHerc0841", "tab:blue"), ("PHerc1447_w058", "1447 w058", "tab:orange"), ("PHerc1447_w060", "1447 w060", "tab:green")]):
        axes[0].bar(x + (i - 1) * w, [e[1][key]["auc"] for e in entries], w, label=lbl, color=col)
        axes[1].bar(x + (i - 1) * w, [e[1][key]["ap"] for e in entries], w, label=lbl, color=col)
    for ax, title, yl, ylim in [
        (axes[0], "Zero-Shot ROC-AUC (All Arms, Seamless stride=32 + 4×TTA)", "ROC-AUC", (0.68, 0.86)),
        (axes[1], "Zero-Shot Average Precision (All Arms, Seamless stride=32 + 4×TTA)", "AP", (0.48, 0.74)),
    ]:
        ax.axvline(3.5, color="black", ls="--", lw=1.0, alpha=0.6)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
        ax.set_ylabel(yl); ax.set_title(title, fontsize=10.5); ax.set_ylim(*ylim); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.5)
    fig.suptitle("Previous Round (Reproduced Seamless) vs. V3 Combined (Shift-Invariant [cal, dz] + Void Negatives + Pretraining + Scaling)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p1 = OUT / "v3_summary_bars.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Visual comparison on unseen PHerc1447 w058 (both central crop AND K A frame!)
    h, ww = w058_item["ct"].shape[1:]
    frames = [(y, x) for y in range(0, h - 1023, 384) for x in range(0, ww - 1023, 384) if w058_item["mask"][y : y + 1024, x : x + 1024].mean() >= 0.30]
    fy, fx = frames[5]  # Exact K A 1cm frame from Row 0!
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.8), dpi=130, facecolor="white")
    panels = [
        ("Raw CT (PHerc1447 w058 K A frame)", w058_item["ct"][6, fy : fy + 1024, fx : fx + 1024], "gray", None),
        ("Ground-Truth Ink (unseen)", w058_item["ink"][fy : fy + 1024, fx : fx + 1024].astype(float), "gray", (0, 1)),
    ]
    for k in ("v3_scratch_rope_base", "v3_pretrained_pure_resunet", "v3_pretrained_rope_base", "v3_pretrained_rope_scaled"):
        r = v3_res[k]["PHerc1447_w058"]
        ocr = ", ".join(f"{d['char']}({d['cls_p']:.2f})" for d in r["letterseg"]["ka_frame_ocr"][:2])
        panels.append((f"{k}\nAP={r['ap']:.3f} AUC={r['auc']:.3f} LS={r['letterseg']['ka_frame_ls']:+.3f}\nOCR: {ocr}", viz_maps[k][fy : fy + 1024, fx : fx + 1024], "magma", (0, 1)))
    for ax, (t, im, cm, cl) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap=cm, vmin=None if cl is None else cl[0], vmax=None if cl is None else cl[1])
        ax.set_title(t, fontsize=9.5)
        ax.axis("off")
    fig.suptitle("V3 Combined Zero-Shot Predictions on Unseen PHerc. 1447 w058 (1 cm K A Frame, Seamless stride=32 + 4×TTA)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p2 = OUT / "v3_w058_visuals.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: PHerc. 1451 void/fracture verification with best V3 model
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 12), dpi=120, facecolor="white")
    for row_i, unit in enumerate(("w1451_11", "t3h_00", "t3yb_12")):
        c = crops_1451[unit]
        for ci, (t, im, cm, cl) in enumerate([
            (f"{unit} (k≈0) Raw CT", c["ct"], "gray", None),
            (f"{best_name} UP (LS={c['ls_up']:+.3f})", c["up"], "magma", (0, 1)),
            (f"{best_name} DOWN (LS={c['ls_dn']:+.3f})", c["dn"], "magma", (0, 1)),
        ]):
            axes[row_i, ci].imshow(im, cmap=cm, vmin=None if cl is None else cl[0], vmax=None if cl is None else cl[1])
            axes[row_i, ci].set_title(t, fontsize=9.5)
            axes[row_i, ci].axis("off")
    fig.suptitle(f"Unread PHerc. 1451 Void/Fracture Verification ({best_name}, Seamless stride=32)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p3 = OUT / "v3_pherc1451_void_fix.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)

    ART_FIG.mkdir(parents=True, exist_ok=True)
    for p in (p1, p2, p3):
        shutil.copy2(p, ART_FIG / p.name)
    print(f"Saved and copied all 3 V3 figures to {OUT} and {ART_FIG}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrain-base", type=int, default=5000)
    p.add_argument("--pretrain-scaled", type=int, default=6000)
    p.add_argument("--sft-base", type=int, default=8000)
    p.add_argument("--sft-scaled", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    # 1) Build shift-invariant unlabeled pretraining bank (21 scrolls, strictly excluding 0841/1447/1451)
    bank = ShiftInvariantBank(device="cuda")
    rng_pv = np.random.default_rng(73917)
    pretrain_val_batches = [bank.sample_pretrain_batch(args.batch, True, rng_pv).cpu() for _ in range(10)]

    # 2) Pretrain all 3 shift-invariant encoders: Pure-ResUNet (12.5M), RoPE-Base (11.2M), RoPE-Scaled (19.0M)
    enc_pure = pretrain_encoder_v3("v3_pure_resunet", bank, pretrain_val_batches, (24, 48, 96, 192), 320, False, steps=args.pretrain_base, batch_size=args.batch)
    enc_rope = pretrain_encoder_v3("v3_rope_base", bank, pretrain_val_batches, (24, 48, 96, 192), 320, True, steps=args.pretrain_base, batch_size=args.batch)
    enc_scaled = pretrain_encoder_v3("v3_rope_scaled", bank, pretrain_val_batches, (32, 64, 128, 256), 384, True, steps=args.pretrain_scaled, batch_size=args.batch)

    # 3) Load exact same expanded donor pool (901 train / 129 donor-val) + unseen eval scrolls
    print("\nLoading expanded donor pool + unseen PHerc0841 & PHerc1447...", flush=True)
    all_donors = load_supervised_studio_tiles(TRAIN_SCROLLS, max_tiles_per_scroll=600, seed=42)
    for it in all_donors:
        has_sup = (it["mask"] > 0).reshape(32, 16, 32, 16).any((1, 3))
        ys, xs = np.nonzero(has_sup[6:26, 6:26])
        if len(ys) > 0:
            it["anchors"] = np.stack(((ys + 6) * 16 + 8, (xs + 6) * 16 + 8), axis=-1)
    train_full, val_items = split_train_val_tiles(all_donors, val_frac=0.12)
    print(f"Donor pool: train={len(train_full)} tiles, val={len(val_items)} tiles", flush=True)

    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_winding("w058"), load_pherc1447_winding("w060")]
    nets = {f: LSM.load(f) for f in ("foldA", "foldB")}

    rng_v = np.random.default_rng(9991)
    val_batches = [tuple(t.cpu() for t in sample_batch_v3(val_items, None, args.batch, rng_v, "cuda", augment=False, n_real_void=0)) for _ in range(16)]

    # 4) Train & evaluate all 4 V3 arms
    arms = [
        ("v3_scratch_rope_base", (24, 48, 96, 192), 320, True, None, args.sft_base),
        ("v3_pretrained_pure_resunet", (24, 48, 96, 192), 320, False, enc_pure, args.sft_base),
        ("v3_pretrained_rope_base", (24, 48, 96, 192), 320, True, enc_rope, args.sft_base),
        ("v3_pretrained_rope_scaled", (32, 64, 128, 256), 384, True, enc_scaled, args.sft_scaled),
    ]
    v3_results, viz_maps, trained_models = {}, {}, {}
    for name, ch, bot_w, use_attn, p_ckpt, st in arms:
        res, vm, mdl = train_and_eval_v3(name, ch, bot_w, use_attn, p_ckpt, train_full, bank, val_batches, eval_841, eval_1447, nets, steps=st, batch_size=args.batch)
        v3_results[name] = res
        viz_maps[name] = vm
        trained_models[name] = mdl.cpu()
        write_json(OUT / "v3_results.json", v3_results)

    # 5) Pick winning V3 model by macro_ap (tie-break macro_auc) & verify PHerc. 1451 void/fracture behavior
    best_name = max(v3_results, key=lambda k: (v3_results[k]["macro_ap"], v3_results[k]["macro_auc"]))
    best_model = trained_models[best_name].cuda().eval()
    res_1451, crops_1451 = verify_pherc1451_void_fix(best_model, best_name, nets)
    write_json(OUT / "v3_pherc1451_check.json", {"best_model": best_name, "units": res_1451})

    # 6) Plot full comparison figures
    repro = json.loads((OUT / "phase1_repro_seamless.json").read_text())
    plot_v3_figures(repro, v3_results, eval_1447[0], viz_maps, crops_1451, best_name)
    print(f"\nALL PHASE 2 V3 COMBINED EXPERIMENTS COMPLETE! Best model: {best_name}", flush=True)


if __name__ == "__main__":
    main()
