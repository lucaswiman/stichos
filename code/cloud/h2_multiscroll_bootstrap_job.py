"""AWS Batch Experiment #1 (Hypothesis 2 Flagship): Multi-Scroll Ancient Greek-Prior Bootstrapping
across 4 completely unlabeled Herculaneum scrolls (PHerc0139, PHerc0172, PHerc0211, PHerc0343),
evaluated 100% strictly zero-shot on never-touched PHerc0841, PHerc1447_w058, and PHerc1447_w060.

Self-contained & deeply auditable:
  - Phase 1: Label-free depth-order selection (fwd vs rev via LetterSeg v1) + label-free 8-view upright
    orientation selection + whole-map LetterSeg v1 on all 4 unlabeled scrolls -> builds matched
    raw_conf (NO Greek prior) and greek_prior (LetterSeg v1-gated) pseudo-label masks + visual audit JPEG.
  - Phase 2: 3 controlled arms from scratch_eq_s0_ema.pt (11.2M MAD-normalized ResUNetHybridSeg, EMA):
      (0) donor_only_cont     : +N steps on donor scrolls (PHerc0814 + PHerc0009B) only (extra-compute control)
      (1) raw_conf_4scroll    : 50% donor + 50% raw_conf pseudo-labels across 4 unlabeled scrolls (no Greek prior)
      (2) greek_prior_4scroll : 50% donor + 50% LetterSeg-gated pseudo-labels across 4 unlabeled scrolls (H2 arm)
    Logs per-step data-loading ms, GPU compute ms, crops/s, VRAM, and ETA; uploads checkpoints after each arm.
  - Phase 3: Exact locked zero-shot eval on never-touched PHerc0841 (48 tiles fwd+rev), PHerc1447_w058 & w060
    (fwd+rev, bare_p, seam, LetterSeg v1 referee, and +Upright LetterSeg v1 refinement) + visual audit JPEG.
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import average_precision_score, roc_auc_score

# --- 1. Self-contained Models (ResUNetHybridSeg 11.2M & LetterSeg v1 ResNet-18) ---

class ResBlock3d(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, c_out // 4), c_out),
            nn.GELU(),
            nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, c_out // 4), c_out),
        )
        self.skip = nn.Identity() if c_in == c_out else nn.Conv3d(c_in, c_out, 1, bias=False)

    def forward(self, x):
        return F.gelu(self.net(x) + self.skip(x))


class ResBlock2d(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, c_out // 4), c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, c_out // 4), c_out),
        )
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1, bias=False)

    def forward(self, x):
        return F.gelu(self.net(x) + self.skip(x))


class RoPE2D(nn.Module):
    def __init__(self, head_dim, theta=10000.0):
        super().__init__()
        half = head_dim // 2
        inv = 1.0 / (theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, h, w, device, dtype):
        fy = torch.arange(h, device=device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        fx = torch.arange(w, device=device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        ang = torch.cat([fy[:, None, :].expand(h, w, -1), fx[None, :, :].expand(h, w, -1)], dim=-1).reshape(h * w, -1)
        return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class RoPESwiGLUBlock(nn.Module):
    def __init__(self, dim, heads=8, mlp_ratio=8 / 3, drop=0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.rope = RoPE2D(self.head_dim)
        self.drop = drop
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio / 16)) * 16
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, h, w):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = self.rope(h, w, x.device, q.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, d))
        a, bg = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * bg)


class ResUNetHybridEncoder(nn.Module):
    def __init__(self, ch=(24, 48, 96, 192), bot_w=320, use_attn=True, attn_layers=2, heads=8):
        super().__init__()
        c0, c1, c2, c3 = ch
        self.ch, self.bot_w, self.use_attn = ch, bot_w, use_attn
        self.e0 = nn.Sequential(nn.Conv3d(2, c0, 3, padding=1, bias=False), nn.GroupNorm(min(8, c0 // 4), c0), nn.GELU(), ResBlock3d(c0, c0))
        self.s0_z = nn.Conv3d(c0, c0, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s0_p = nn.Sequential(nn.Conv2d(c0 * 8, c1, 1, bias=False), nn.GroupNorm(min(8, c1 // 4), c1), nn.GELU())
        self.e1 = nn.Sequential(nn.Conv3d(c0, c1, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c1), nn.GELU(), ResBlock3d(c1, c1), ResBlock3d(c1, c1))
        self.s1_z = nn.Conv3d(c1, c1, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s1_p = nn.Sequential(nn.Conv2d(c1 * 4, c2, 1, bias=False), nn.GroupNorm(8, c2), nn.GELU())
        self.e2 = nn.Sequential(nn.Conv3d(c1, c2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c2), nn.GELU(), ResBlock3d(c2, c2), ResBlock3d(c2, c2))
        self.s2_z = nn.Conv3d(c2, c2, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s2_p = nn.Sequential(nn.Conv2d(c2 * 2, c3, 1, bias=False), nn.GroupNorm(8, c3), nn.GELU())
        self.e3 = nn.Sequential(nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c3), nn.GELU(), ResBlock3d(c3, c3), ResBlock3d(c3, c3))
        self.bot_p = nn.Sequential(nn.Conv2d(c3 * 2, bot_w, 1, bias=False), nn.GroupNorm(8, bot_w), nn.GELU())
        self.bot_blocks = nn.ModuleList([RoPESwiGLUBlock(bot_w, heads=heads) for _ in range(attn_layers)])
        self.bot_norm = nn.LayerNorm(bot_w)

    def forward(self, x):
        b, _, _, h, w = x.shape
        f0 = self.e0(x)
        s0 = self.s0_p(self.s0_z(f0).reshape(b, -1, h, w))
        f1 = self.e1(f0)
        s1 = self.s1_p(self.s1_z(f1).reshape(b, -1, h // 2, w // 2))
        f2 = self.e2(f1)
        s2 = self.s2_p(self.s2_z(f2).reshape(b, -1, h // 4, w // 4))
        f3 = self.e3(f2)
        bot = self.bot_p(f3.reshape(b, -1, h // 8, w // 8))
        bh, bw = bot.shape[-2], bot.shape[-1]
        tok = bot.flatten(2).transpose(1, 2)
        for blk in self.bot_blocks:
            tok = blk(tok, bh, bw)
        u3 = self.bot_norm(tok).transpose(1, 2).reshape(b, self.bot_w, bh, bw)
        return s0, s1, s2, u3


class ResUNetHybridDecoder(nn.Module):
    def __init__(self, ch=(24, 48, 96, 192), bot_w=320, out_ch=1):
        super().__init__()
        c0, c1, c2, c3 = ch
        self.d2 = nn.Sequential(ResBlock2d(bot_w + c3, c3), ResBlock2d(c3, c3))
        self.d1 = nn.Sequential(ResBlock2d(c3 + c2, c2), ResBlock2d(c2, c2))
        self.d0 = nn.Sequential(ResBlock2d(c2 + c1, c1), ResBlock2d(c1, c1))
        self.head = nn.Conv2d(c1, out_ch, 1)

    def forward(self, s0, s1, s2, u3):
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u0)


class ResUNetHybridSeg(nn.Module):
    def __init__(self, ch=(24, 48, 96, 192), bot_w=320):
        super().__init__()
        self.encoder = ResUNetHybridEncoder(ch=ch, bot_w=bot_w, use_attn=True)
        self.decoder = ResUNetHybridDecoder(ch=ch, bot_w=bot_w, out_ch=1)

    def forward(self, x):
        return self.decoder(*self.encoder(x))[:, 0]


def cb(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class LetterSegV1(nn.Module):
    """Exact state-dict-compatible LetterSeg v1 (ResNet-18 U-Net with ink/cls/ctr heads)."""
    def __init__(self):
        super().__init__()
        m = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)
        self.pool = m.maxpool
        self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.d4 = cb(512 + 256, 128)
        self.d3 = cb(128 + 128, 96)
        self.d2 = cb(96 + 64, 64)
        self.d1 = cb(64 + 64, 32)
        self.d0 = cb(32 + 1, 16)
        self.out = nn.Conv2d(16, 1, 1)
        self.cls = nn.Sequential(cb(64, 96), nn.Conv2d(96, 25, 1))
        self.ctr = nn.Sequential(cb(64, 32), nn.Conv2d(32, 1, 1))

    def forward(self, sx):
        x = (sx.repeat(1, 3, 1, 1) - 0.45) / 0.25
        st = self.stem(x)
        e1 = self.l1(self.pool(st))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        d = self.d4(up(e4, e3))
        d = self.d3(up(d, e2))
        d2 = self.d2(up(d, e1))
        d = self.d1(up(d2, st))
        d = self.d0(up(d, sx))
        return self.out(d), self.cls(d2), self.ctr(d2)


# --- 2. Normalization, Loss, Seamless Inference, and LetterSeg Helpers ---

def prepare_mad_dz_16(raw_b16hw):
    b = raw_b16hw.shape[0]
    x = raw_b16hw.float().clamp(0.0, 255.0)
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
    padded = torch.cat((v[:, :1], v, v[:, -1:]), dim=1)
    ch1 = ((padded[:, 2:] - padded[:, :-2]) / (2.0 * scale)).clamp(-4.0, 4.0)
    return torch.nan_to_num(torch.stack((ch0, ch1), dim=1), nan=0.0, posinf=0.0, neginf=0.0)


def central96_hardneg_bce_dice(logits, labels):
    lg = logits[:, 16:112, 16:112]
    lb = labels[:, 16:112, 16:112]
    valid = lb > 0
    if valid.sum() == 0:
        return logits.sum() * 0.0
    tgt = (lb == 2).float()
    raw_bce = F.binary_cross_entropy_with_logits(lg.float(), tgt, reduction="none")
    with torch.no_grad():
        p = torch.sigmoid(lg.float())
        w_pix = torch.where(tgt < 0.5, 1.0 + 2.0 * (p * p), torch.ones_like(p))
    w_val = w_pix * valid.float()
    bce = (raw_bce * w_val).sum() / w_val.sum().clamp_min(1.0)
    prob = torch.sigmoid(lg.float()) * valid.float()
    t = tgt * valid.float()
    has_pos = t.sum((1, 2)) > 0.5
    if has_pos.any():
        inter = (prob * t).sum((1, 2))
        denom = prob.sum((1, 2)) + t.sum((1, 2))
        dice = 1.0 - ((2.0 * inter[has_pos] + 1.0) / (denom[has_pos] + 1.0)).mean()
        return 0.55 * bce + 0.45 * dice
    return bce


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0)))


def seam_ratio(prob_hw):
    gx = np.abs(np.diff(prob_hw, axis=1)).mean(0)
    gy = np.abs(np.diff(prob_hw, axis=0)).mean(1)
    return float(max(gx.max() / (np.median(gx) + 1e-6), gy.max() / (np.median(gy) + 1e-6)))


def soft_rank(p):
    b = p.shape[0]
    v = p.reshape(b, -1).float()
    s, _ = v.sort(dim=1, descending=True)
    n = v.shape[1]
    vmin = v.min(1).values
    nfloor = (v > vmin[:, None] + 1e-6).sum(1)
    k28 = torch.minimum(torch.full_like(nfloor, int(0.28 * n)), nfloor)
    k05 = torch.minimum(torch.full_like(nfloor, int(0.05 * n)), nfloor)
    t28 = s.gather(1, (k28 - 1).clamp(min=0)[:, None])
    t05 = s.gather(1, (k05.clamp(min=1) - 1)[:, None])
    sr = ((v - t28) / (t05 - t28).clamp(min=1e-6)).clamp(0, 1) * (k28 >= 1)[:, None]
    return sr.view_as(p)


def shuf_1024(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128)
    B = B[torch.randperm(64, generator=g, device=P.device)]
    return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)


@torch.inference_mode()
def lscore_192(net, P, nshuf=4):
    def pr(Q):
        x = soft_rank(F.adaptive_avg_pool2d(Q[None, None], 192)).view(1, 1, 192, 192)
        return float(torch.sigmoid(net(x)[2].float())[0, 0].flatten().topk(40).values.mean())
    a = pr(P)
    out = []
    for s in range(nshuf):
        g = torch.Generator(device=P.device)
        g.manual_seed(s)
        out.append(a - pr(shuf_1024(P, g)))
    return float(np.mean(out))


@torch.inference_mode()
def referee_score_map(prob_hw, mask_hw, nets, device="cuda"):
    h, w = prob_hw.shape
    frames = [(y, x) for y in range(0, h - 1023, 384) for x in range(0, w - 1023, 384) if mask_hw[y : y + 1024, x : x + 1024].mean() >= 0.30]
    if not frames:
        return {"ls_mean": 0.0, "n_frames": 0}
    T = torch.from_numpy(np.nan_to_num(prob_hw.astype(np.float32), nan=0.0)).to(device)
    scores = []
    for y, x in frames:
        sub = T[y : y + 1024, x : x + 1024]
        sA = 0.5 * (lscore_192(nets["A"], sub) + lscore_192(nets["A"], sub.flip(1)))
        sB = 0.5 * (lscore_192(nets["B"], sub) + lscore_192(nets["B"], sub.flip(1)))
        scores.append(0.5 * (sA + sB))
    return {"ls_mean": float(np.mean(scores)), "n_frames": len(frames)}


def view_dihedral(arr, k):
    a = arr[:, ::-1] if k >= 4 else arr
    return np.ascontiguousarray(np.rot90(a, k % 4))


def inv_dihedral(arr, k):
    a = np.rot90(arr, -(k % 4))
    a = a[:, ::-1] if k >= 4 else a
    return np.ascontiguousarray(a)


@torch.inference_mode()
def infer_letterseg_whole(nets, prob_hw, stride=256, device="cuda"):
    h0, w0 = prob_hw.shape
    h, w = max(h0, 1024), max(w0, 1024)
    T = torch.zeros((h, w), device=device, dtype=torch.float32)
    T[:h0, :w0] = torch.from_numpy(np.ascontiguousarray(np.nan_to_num(prob_hw.astype(np.float32), nan=0.0))).to(device)
    ys = sorted(set(list(range(0, h - 1023, stride)) + [h - 1024]))
    xs = sorted(set(list(range(0, w - 1023, stride)) + [w - 1024]))
    coords = [(y, x) for y in ys for x in xs]
    h4, w4 = h // 4, w // 4
    ink4 = torch.zeros((h4, w4), device=device)
    let4 = torch.zeros((h4, w4), device=device)
    ctr4 = torch.zeros((h4, w4), device=device)
    cls4 = torch.zeros((24, h4, w4), device=device)
    cnt4 = torch.zeros((h4, w4), device=device)
    n_list = list(nets.values())
    for i in range(0, len(coords), 24):
        bc = coords[i : i + 24]
        x_in = torch.stack([F.interpolate(T[y : y + 1024, x : x + 1024][None, None], size=192, mode="area")[0] for y, x in bc])
        x_in = soft_rank(x_in).view(len(bc), 1, 192, 192)
        zi_m = torch.zeros((len(bc), 256, 256), device=device)
        zl_m = torch.zeros((len(bc), 256, 256), device=device)
        zh_m = torch.zeros((len(bc), 256, 256), device=device)
        zc_m = torch.zeros((len(bc), 24, 256, 256), device=device)
        for net in n_list:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zi, zc, zh = net(x_in)
            pi = F.interpolate(torch.sigmoid(zi.float()), size=256, mode="bilinear", align_corners=False)[:, 0]
            pc = F.interpolate(F.softmax(zc.float(), dim=1), size=256, mode="bilinear", align_corners=False)
            ph = F.interpolate(torch.sigmoid(zh.float()), size=256, mode="bilinear", align_corners=False)[:, 0]
            zi_m += pi / len(n_list)
            zl_m += (1.0 - pc[:, 24]) / len(n_list)
            zc_m += pc[:, :24] / len(n_list)
            zh_m += ph / len(n_list)
        for j, (y, x) in enumerate(bc):
            sl = (slice(y // 4, y // 4 + 256), slice(x // 4, x // 4 + 256))
            ink4[sl] += zi_m[j]; let4[sl] += zl_m[j]; ctr4[sl] += zh_m[j]; cls4[(slice(None),) + sl] += zc_m[j]; cnt4[sl] += 1.0
    cnt4 = cnt4.clamp_min(1.0)
    ink4 = (ink4 / cnt4)[: h0 // 4 + 1, : w0 // 4 + 1]
    let4 = (let4 / cnt4)[: h0 // 4 + 1, : w0 // 4 + 1]
    ctr4 = (ctr4 / cnt4)[: h0 // 4 + 1, : w0 // 4 + 1]
    cls4 = (cls4 / cnt4)[:, : h0 // 4 + 1, : w0 // 4 + 1]
    ink_hw = F.interpolate(ink4[None, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    let_hw = F.interpolate(let4[None, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return ink_hw, let_hw, ctr4, cls4, ink4


@torch.inference_mode()
def orientation_criterion(ctr4, cls4, ink4):
    pk = (ctr4 == F.max_pool2d(ctr4[None, None], 71, 1, 35)[0, 0]) & (ctr4 > 0.03)
    ys, xs = torch.nonzero(pk, as_tuple=True)
    if len(ys) == 0:
        return {"ctr": 0.0, "share": 0.0, "score": 0.0}
    ord_i = torch.argsort(ctr4[ys, xs], descending=True)[:40]
    ctrs, shares = [], []
    h4, w4 = ctr4.shape
    for idx in ord_i.tolist():
        cy, cx = int(ys[idx]), int(xs[idx])
        ctrs.append(float(ctr4[cy, cx]))
        a, b = max(0, cy - 20), min(h4, cy + 21)
        c, d = max(0, cx - 20), min(w4, cx + 21)
        sc = (cls4[:, a:b, c:d] * ink4[a:b, c:d]).sum((1, 2))
        shares.append(float(sc.max() / sc.sum().clamp_min(1e-8)))
    mc, ms = float(np.mean(ctrs)), float(np.mean(shares))
    return {"ctr": mc, "share": ms, "score": mc * ms}


@torch.inference_mode()
def infer_seamless_mad_128(model, ct_16hw, stride=32, batch_size=64, tta=4, device="cuda"):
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
    win2d = torch.from_numpy(np.outer(win, win)).to(device)
    acc = torch.zeros((hp, wp), device=device, dtype=torch.float32)
    wgt = torch.zeros((hp, wp), device=device, dtype=torch.float32)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        bc = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 128, x : x + 128] for y, x in bc]).astype(np.float32)
        x_in = prepare_mad_dz_16(torch.from_numpy(arr).to(device))
        lg_acc = torch.zeros((len(bc), 128, 128), device=device, dtype=torch.float32)
        for krot in range(tta):
            xr = x_in.rot90(krot, (-2, -1)) if krot else x_in
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(xr).float()
            if krot:
                lg = lg.rot90(-krot, (-2, -1))
            lg_acc += lg / float(tta)
        for (y, x), lg in zip(bc, lg_acc, strict=True):
            acc[y : y + 128, x : x + 128] += lg * win2d
            wgt[y : y + 128, x : x + 128] += win2d
    return (acc / wgt.clamp_min(1e-6))[pad : pad + h, pad : pad + w].cpu().numpy()


# --- 3. S3 Helpers & Data Samplers ---

def s3_sync_down(s3, bucket, prefix, local_dir):
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    pag = s3.get_paginator("list_objects_v2")
    n_files = total_bytes = 0
    for page in pag.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(prefix) :].lstrip("/")
            if not rel:
                continue
            dst = local_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or dst.stat().st_size != obj["Size"]:
                s3.download_file(bucket, key, str(dst))
            n_files += 1
            total_bytes += obj["Size"]
    dt = max(time.monotonic() - t0, 1e-3)
    print(f"[S3 DOWN] {n_files} files ({total_bytes/1e6:.1f} MB) in {dt:.1f}s ({total_bytes/1e6/dt:.1f} MB/s)", flush=True)


def s3_upload(s3, bucket, key, local_path):
    if s3 is None:
        return
    s3.upload_file(str(local_path), bucket, key)
    print(f"[S3 UP]   s3://{bucket}/{key} ({Path(local_path).stat().st_size/1e6:.2f} MB)", flush=True)


def sample_donor_batch(donor_ct, donor_mask, donor_scroll, donor_is_bare, donor_anchors, batch_size, rng, device, bare_frac=0.25):
    """Sample balanced 128x128x16 crops from packed donor tiles (PHerc0814 + PHerc0009B)."""
    raw192 = np.empty((batch_size, 16, 192, 192), dtype=np.uint8)
    lab192 = np.empty((batch_size, 1, 192, 192), dtype=np.float32)
    scrolls = sorted(donor_anchors["mix"].keys())
    for i in range(batch_size):
        sc = scrolls[i % len(scrolls)]
        use_bare = (rng.random() < bare_frac) and (len(donor_anchors["bare"].get(sc, [])) > 0)
        pool = donor_anchors["bare"][sc] if use_bare else donor_anchors["mix"][sc]
        idx = pool[int(rng.integers(len(pool)))]
        anc = donor_anchors["pts"][idx]
        cy, cx = anc[int(rng.integers(len(anc)))]
        cy = int(np.clip(cy + rng.integers(-24, 25), 96, 512 - 96))
        cx = int(np.clip(cx + rng.integers(-24, 25), 96, 512 - 96))
        raw192[i] = donor_ct[idx, :, cy - 96 : cy + 96, cx - 96 : cx + 96]
        lab192[i, 0] = donor_mask[idx, cy - 96 : cy + 96, cx - 96 : cx + 96]

    ct_t = torch.from_numpy(raw192).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab192).to(device, dtype=torch.float32)
    angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=batch_size), device=device, dtype=torch.float32)
    fh = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
    fv = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
    sc_jit = torch.as_tensor(rng.uniform(0.88, 1.12, size=batch_size), device=device, dtype=torch.float32)
    scale = (128.0 / 192.0) * sc_jit
    c, s = torch.cos(angles) * scale, torch.sin(angles) * scale
    sx, sy = torch.where(fh, -1.0, 1.0), torch.where(fv, -1.0, 1.0)
    theta = torch.zeros(batch_size, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1] = c * sx, -s * sy
    theta[:, 1, 0], theta[:, 1, 1] = s * sx, c * sy
    grid = F.affine_grid(theta, (batch_size, 1, 128, 128), align_corners=False)
    ct128 = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    lb128 = F.grid_sample(lb_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()
    shifts = rng.integers(-2, 3, size=batch_size)
    zb = torch.arange(16, device=device)
    for i, sh in enumerate(shifts):
        if sh != 0:
            ct128[i] = ct128[i, (zb + int(sh)).clamp(0, 15)]
    gain = torch.as_tensor(rng.uniform(0.80, 1.20, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    bias = torch.as_tensor(rng.uniform(-16.0, 16.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    ct128 = (ct128 * gain + bias + torch.randn_like(ct128) * 3.0).clamp(0.0, 255.0)
    return prepare_mad_dz_16(ct128), lb128


def sample_pseudo_batch(scroll_bank, mask_key, batch_size, rng, device):
    """Sample balanced 128x128x16 crops across all 4 unlabeled scrolls using precomputed anchor coordinates."""
    raw = np.empty((batch_size, 16, 128, 128), dtype=np.uint8)
    lab = np.empty((batch_size, 128, 128), dtype=np.int64)
    names = [s["name"] for s in scroll_bank if len(s[f"{mask_key}_sup"]) > 0]
    by_name = {s["name"]: s for s in scroll_bank}
    for i in range(batch_size):
        s = by_name[names[i % len(names)]]
        ct = s["ct"]
        pm = s[mask_key]
        _, h, w = ct.shape
        ink_pts = s[f"{mask_key}_ink"]
        sup_pts = s[f"{mask_key}_sup"]
        if len(ink_pts) > 0 and rng.random() < 0.65:
            cy, cx = ink_pts[int(rng.integers(len(ink_pts)))]
            cy = int(np.clip(cy + rng.integers(-40, 41), 64, h - 64))
            cx = int(np.clip(cx + rng.integers(-40, 41), 64, w - 64))
        else:
            cy, cx = sup_pts[int(rng.integers(len(sup_pts)))]
            cy = int(np.clip(cy + rng.integers(-32, 33), 64, h - 64))
            cx = int(np.clip(cx + rng.integers(-32, 33), 64, w - 64))
        c = ct[:, cy - 64 : cy + 64, cx - 64 : cx + 64]
        m = pm[cy - 64 : cy + 64, cx - 64 : cx + 64]
        k = int(rng.integers(4))
        fl = bool(rng.integers(2))
        if k:
            c = np.rot90(c, k, axes=(1, 2))
            m = np.rot90(m, k, axes=(0, 1))
        if fl:
            c = c[:, :, ::-1]
            m = m[:, ::-1]
        raw[i] = c
        lab[i] = m
    ct_t = torch.from_numpy(raw).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab).to(device, dtype=torch.long)
    gain = torch.as_tensor(rng.uniform(0.88, 1.12, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    bias = torch.as_tensor(rng.uniform(-10.0, 10.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    ct_t = (ct_t * gain + bias + torch.randn_like(ct_t) * 2.5).clamp(0.0, 255.0)
    return prepare_mad_dz_16(ct_t), lb_t


def eval_zero_shot_locked(model, tag, eval_841, eval_1447, ls_nets, stride=32, tta=4, device="cuda"):
    """Exact locked zero-shot eval on never-touched PHerc0841, PHerc1447_w058, PHerc1447_w060."""
    t0 = time.monotonic()
    p8_f, p8_r, t8 = [], [], []
    for ct_t, m_t in zip(eval_841["ct"], eval_841["mask"]):
        lf = infer_seamless_mad_128(model, ct_t, stride=stride, batch_size=64, tta=tta, device=device)
        lr_ = infer_seamless_mad_128(model, ct_t[::-1].copy(), stride=max(48, stride), batch_size=64, tta=max(1, tta // 2), device=device)
        m = m_t > 0
        p8_f.append(sigmoid_np(lf)[m]); p8_r.append(sigmoid_np(lr_)[m]); t8.append(m_t[m] == 2)
    p8_f, p8_r, t8 = np.concatenate(p8_f), np.concatenate(p8_r), np.concatenate(t8)
    row = {
        "PHerc0841": {
            "ap": float(average_precision_score(t8, p8_f)),
            "auc": float(roc_auc_score(t8, p8_f)),
            "rev_auc": float(roc_auc_score(t8, p8_r)),
        }
    }
    w_maps = {}
    for w in eval_1447:
        wn = w["name"]
        lf = infer_seamless_mad_128(model, w["ct"], stride=stride, batch_size=64, tta=tta, device=device)
        lr_ = infer_seamless_mad_128(model, w["ct"][::-1].copy(), stride=max(48, stride), batch_size=64, tta=max(1, tta // 2), device=device)
        pf, pr = sigmoid_np(lf), sigmoid_np(lr_)
        w_maps[wn] = pf
        m, ink = w["mask"], w["ink"]
        rf_f = referee_score_map(pf, m, ls_nets, device=device)
        rf_r = referee_score_map(pr, m, ls_nets, device=device)
        # Also test upright LetterSeg v1 refinement on top!
        g_ink, _, _, _, _ = infer_letterseg_whole(ls_nets, pf, stride=256, device=device)
        b50 = 0.5 * pf + 0.5 * g_ink
        row[wn] = {
            "ap": float(average_precision_score(ink[m], pf[m])),
            "auc": float(roc_auc_score(ink[m], pf[m])),
            "rev_auc": float(roc_auc_score(ink[m], pr[m])),
            "seam_ratio": seam_ratio(pf),
            "bare_mean_prob": float(pf[m & (~ink)].mean()),
            "ink_mean_prob": float(pf[m & ink].mean()),
            "ls_v1_fwd": rf_f["ls_mean"],
            "ls_v1_rev": rf_r["ls_mean"],
            "ls_v1_gap": rf_f["ls_mean"] - rf_r["ls_mean"],
            "plus_greek_pure_ap": float(average_precision_score(ink[m], g_ink[m])),
            "plus_greek_pure_auc": float(roc_auc_score(ink[m], g_ink[m])),
            "plus_greek_b50_ap": float(average_precision_score(ink[m], b50[m])),
        }
    row["macro_ap"] = float(np.mean([row["PHerc0841"]["ap"], row["PHerc1447_w058"]["ap"], row["PHerc1447_w060"]["ap"]]))
    row["macro_auc"] = float(np.mean([row["PHerc0841"]["auc"], row["PHerc1447_w058"]["auc"], row["PHerc1447_w060"]["auc"]]))
    row["eval_sec"] = float(time.monotonic() - t0)
    r8, r58, r60 = row["PHerc0841"], row["PHerc1447_w058"], row["PHerc1447_w060"]
    print(
        f"  EVAL [{tag:20s}] 841={r8['ap']:.3f}/{r8['auc']:.3f}(r={r8['rev_auc']:.2f}) | "
        f"w058={r58['ap']:.3f}/{r58['auc']:.3f}(r={r58['rev_auc']:.2f}, bare={r58['bare_mean_prob']:.2f}, +G={r58['plus_greek_pure_ap']:.3f}) | "
        f"w060={r60['ap']:.3f}/{r60['auc']:.3f}(r={r60['rev_auc']:.2f}, +G50={r60['plus_greek_b50_ap']:.3f}) | "
        f"Macro={row['macro_ap']:.4f}/{row['macro_auc']:.4f} [{row['eval_sec']:.0f}s]",
        flush=True,
    )
    return row, w_maps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", default="")
    p.add_argument("--s3-prefix", default="tmp/h2_bootstrap")
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--work-dir", default="/tmp/h2_bootstrap")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="Fast local verification smoke mode (12 steps, coarse stride)")
    args = p.parse_args()

    t_job = time.monotonic()
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    work = Path(args.work_dir)
    data_dir = work / "data"
    out_dir = work / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hardware & disk audit
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    du = shutil.disk_usage(str(work))
    print(f"=== H2 MULTI-SCROLL GREEK-PRIOR BOOTSTRAP (smoke={args.smoke}) ===", flush=True)
    print(f"Hardware: GPU={gpu_name} ({vram_gb:.1f} GB VRAM), CPUs={os.cpu_count()}, free_disk={du.free/1e9:.1f} GB", flush=True)

    s3 = None
    if args.bucket:
        import boto3
        s3 = boto3.client("s3", region_name=args.region)
        s3_sync_down(s3, args.bucket, f"{args.s3_prefix}/data/", data_dir)

    # Load base zero-shot ResUNet & frozen LetterSeg v1
    base_ckpt = data_dir / "scratch_eq_s0_ema.pt"
    base_model = ResUNetHybridSeg().to(device)
    base_model.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True))
    base_model.eval()
    ls_nets = {}
    for k, fn in (("A", "foldA.pt"), ("B", "foldB.pt")):
        net = LetterSegV1().to(device)
        net.load_state_dict(torch.load(data_dir / fn, map_location="cpu", weights_only=True))
        ls_nets[k] = net.eval()
    print("Loaded base scratch_eq_s0_ema.pt (11.2M) + frozen LetterSeg v1 (foldA/foldB)", flush=True)

    # Load packed donor tiles (PHerc0814 + PHerc0009B ONLY)
    dz = np.load(data_dir / "donor_train.npz")
    donor_ct = dz["ct"]          # (N, 16, 512, 512) uint8
    donor_mask = dz["mask"]      # (N, 512, 512) uint8
    donor_scroll = dz["scroll"]  # (N,) str
    donor_is_bare = dz["is_bare"]
    donor_anchors = {"mix": {}, "bare": {}, "pts": []}
    for idx in range(len(donor_ct)):
        sc = str(donor_scroll[idx])
        (donor_anchors["bare"] if donor_is_bare[idx] else donor_anchors["mix"]).setdefault(sc, []).append(idx)
        has_sup = (donor_mask[idx] > 0).reshape(32, 16, 32, 16).any((1, 3))
        ys, xs = np.nonzero(has_sup[6:26, 6:26])
        pts = np.stack(((ys + 6) * 16 + 8, (xs + 6) * 16 + 8), axis=-1) if len(ys) else np.array([[256, 256]])
        donor_anchors["pts"].append(pts)
    print(f"Loaded donor replay bank: {len(donor_ct)} tiles ({ {k: len(v) for k, v in donor_anchors['mix'].items()} } mix, { {k: len(v) for k, v in donor_anchors['bare'].items()} } bare)", flush=True)

    # Load locked never-touched zero-shot eval sets (PHerc0841 + PHerc1447 w058/w060)
    z841 = np.load(data_dir / "eval_0841.npz")
    eval_841 = {"ct": z841["ct"][: (4 if args.smoke else len(z841["ct"]))], "mask": z841["mask"][: (4 if args.smoke else len(z841["mask"]))]}
    eval_1447 = []
    for wn in ("w058", "w060"):
        zw = np.load(data_dir / f"eval_1447_{wn}.npz")
        eval_1447.append({"name": f"PHerc1447_{wn}", "ct": zw["ct"], "ink": zw["ink"].astype(bool), "mask": zw["mask"].astype(bool)})

    # =========================================================================
    # PHASE 1: Label-free depth-order, orientation, & pseudo-labeling on 4 unlabeled scrolls
    # =========================================================================
    print("\n================ PHASE 1: PSEUDO-LABELING 4 UNLABELED SCROLLS ================", flush=True)
    scroll_names = ["PHerc0139", "PHerc0172", "PHerc0211", "PHerc0343"]
    if args.smoke:
        scroll_names = scroll_names[:2]
    scroll_bank = []
    phase1_audit = {}
    preview_panels = []

    inf_stride = 64 if args.smoke else 32
    inf_tta = 1 if args.smoke else 2

    for sname in scroll_names:
        t_sc = time.monotonic()
        zs = np.load(data_dir / f"unlabeled_{sname}.npz")
        ct = zs["ct"]              # (16, H, W) uint8
        va = zs["valid"].astype(bool)
        if args.smoke:
            ct = ct[:, :1024, :1024]
            va = va[:1024, :1024]
        _, h, w = ct.shape

        # 1a) Label-free depth-order check on a central 1536x1536 (or full if smaller) probe via LetterSeg v1
        ph, pw = min(h, 1536), min(w, 1536)
        py0, px0 = (h - ph) // 2, (w - pw) // 2
        ct_pr = ct[:, py0 : py0 + ph, px0 : px0 + pw]
        va_pr = va[py0 : py0 + ph, px0 : px0 + pw]
        p_pr_f = sigmoid_np(infer_seamless_mad_128(base_model, ct_pr, stride=64, batch_size=64, tta=1, device=device))
        p_pr_r = sigmoid_np(infer_seamless_mad_128(base_model, ct_pr[::-1].copy(), stride=64, batch_size=64, tta=1, device=device))
        ls_f = referee_score_map(p_pr_f, va_pr, ls_nets, device=device)["ls_mean"]
        ls_r = referee_score_map(p_pr_r, va_pr, ls_nets, device=device)["ls_mean"]
        use_rev = bool(ls_r > ls_f + 0.005)
        if use_rev:
            ct = np.ascontiguousarray(ct[::-1])

        # 1b) Full-canvas seamless inference in chosen depth order
        t_inf0 = time.monotonic()
        p_ct = sigmoid_np(infer_seamless_mad_128(base_model, ct, stride=inf_stride, batch_size=64, tta=inf_tta, device=device))
        t_inf = time.monotonic() - t_inf0

        # 1c) Label-free 8-dihedral-view orientation selection via LetterSeg v1
        t_ls0 = time.monotonic()
        best_k, best_sc, view_scores = 0, -1.0, {}
        for k in range(8):
            pv = view_dihedral(p_ct, k)
            _, _, ctr4, cls4, ink4 = infer_letterseg_whole(ls_nets, pv, stride=384, device=device)
            cr = orientation_criterion(ctr4, cls4, ink4)
            view_scores[str(k)] = round(cr["score"], 4)
            if cr["score"] > best_sc:
                best_sc, best_k = cr["score"], k
        pv_best = view_dihedral(p_ct, best_k)
        ink_v, let_v, _, _, _ = infer_letterseg_whole(ls_nets, pv_best, stride=256, device=device)
        ls_ink = inv_dihedral(ink_v, best_k)
        ls_let = inv_dihedral(let_v, best_k)
        t_ls = time.monotonic() - t_ls0

        # 1d) Build matched raw_conf (NO Greek prior) and greek_prior (LetterSeg v1-gated) pseudo-label masks
        m_raw = np.zeros((h, w), dtype=np.uint8)
        m_raw[va & (p_ct <= 0.15)] = 1
        m_raw[va & (p_ct >= 0.72)] = 2

        m_grk = np.zeros((h, w), dtype=np.uint8)
        m_grk[va & (ls_ink <= 0.10) & (p_ct <= 0.65)] = 1
        m_grk[va & (p_ct >= 0.45) & (ls_ink >= 0.60) & (ls_let >= 0.40)] = 2

        # Precompute coarse 16px-strided interior anchor pools for fast O(1) crop sampling!
        entry = {"name": sname, "ct": ct, "raw_conf": m_raw, "greek_prior": m_grk}
        for mk, arr in (("raw_conf", m_raw), ("greek_prior", m_grk)):
            inner = arr[64 : h - 64 : 8, 64 : w - 64 : 8]
            yi, xi = np.nonzero(inner == 2)
            ys, xs = np.nonzero(inner > 0)
            entry[f"{mk}_ink"] = np.stack((yi * 8 + 64, xi * 8 + 64), axis=-1) if len(yi) else np.empty((0, 2), dtype=np.int32)
            entry[f"{mk}_sup"] = np.stack((ys * 8 + 64, xs * 8 + 64), axis=-1) if len(ys) else np.empty((0, 2), dtype=np.int32)
        scroll_bank.append(entry)

        audit = {
            "shape": [int(h), int(w)],
            "valid_px": int(va.sum()),
            "ls_probe_fwd": round(ls_f, 4),
            "ls_probe_rev": round(ls_r, 4),
            "chosen_depth": "rev" if use_rev else "fwd",
            "chosen_view_k": best_k,
            "view_scores": view_scores,
            "raw_conf_ink_px": int((m_raw == 2).sum()),
            "raw_conf_bare_px": int((m_raw == 1).sum()),
            "greek_prior_ink_px": int((m_grk == 2).sum()),
            "greek_prior_bare_px": int((m_grk == 1).sum()),
            "t_ct_infer_s": round(t_inf, 1),
            "t_ls_s": round(t_ls, 1),
            "t_total_s": round(time.monotonic() - t_sc, 1),
        }
        phase1_audit[sname] = audit
        print(
            f"  [{sname:9s}] shape={h}x{w} depth={audit['chosen_depth']}(f={ls_f:+.3f},r={ls_r:+.3f}) view={best_k} | "
            f"raw(ink={audit['raw_conf_ink_px']:,}, bare={audit['raw_conf_bare_px']:,}) | "
            f"greek(ink={audit['greek_prior_ink_px']:,}, bare={audit['greek_prior_bare_px']:,}) | "
            f"t_ct={t_inf:.1f}s t_ls={t_ls:.1f}s",
            flush=True,
        )

        # Save a crisp 1024x1024 preview centered on highest Greek ink density for visual audit!
        cy, cx = h // 2, w // 2
        if len(entry["greek_prior_ink"]) > 0:
            pt = entry["greek_prior_ink"][len(entry["greek_prior_ink"]) // 2]
            cy, cx = int(np.clip(pt[0], 512, h - 512)), int(np.clip(pt[1], 512, w - 512))
        y0, y1 = max(0, cy - 512), min(h, cy + 512)
        x0, x1 = max(0, cx - 512), min(w, cx + 512)
        preview_panels.append((sname, ct[7, y0:y1, x0:x1], p_ct[y0:y1, x0:x1], ls_ink[y0:y1, x0:x1], m_raw[y0:y1, x0:x1], m_grk[y0:y1, x0:x1]))

    # Render Phase 1 visual audit (<400 KB JPEG) and upload immediately to S3!
    fig, axes = plt.subplots(len(preview_panels), 5, figsize=(16, 3.2 * len(preview_panels)), facecolor="white")
    if len(preview_panels) == 1:
        axes = axes[None]
    titles = ["Raw CT", "Zero-Shot p_ct", "LetterSeg v1 ls_ink", "raw_conf mask", "greek_prior mask"]
    for ri, (sn, c_im, p_im, l_im, mr_im, mg_im) in enumerate(preview_panels):
        for ci, (im, cm, cl) in enumerate(((c_im, "gray", None), (p_im, "magma", (0, 1)), (l_im, "magma", (0, 1)), (mr_im, "viridis", (0, 2)), (mg_im, "viridis", (0, 2)))):
            ax = axes[ri, ci]
            ax.imshow(im, cmap=cm, vmin=None if cl is None else cl[0], vmax=None if cl is None else cl[1])
            ax.set_title(f"{sn}: {titles[ci]}", fontsize=9, fontweight="bold")
            ax.axis("off")
    fig.tight_layout()
    p1_jpg = out_dir / "audit_pseudo_4scrolls.jpg"
    fig.savefig(p1_jpg, bbox_inches="tight", dpi=100)
    plt.close(fig)
    s3_upload(s3, args.bucket, f"{args.s3_prefix}/outputs/audit_pseudo_4scrolls.jpg", p1_jpg)

    results = {
        "config": vars(args),
        "hardware": {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "cpus": os.cpu_count()},
        "phase1_unlabeled_scrolls": phase1_audit,
        "phase2_training_audit": {},
        "phase3_zero_shot_eval": {},
    }

    # Evaluate unmodified baseline first!
    print("\n================ BASELINE LOCKED ZERO-SHOT EVAL ================", flush=True)
    eval_stride = 64 if args.smoke else 32
    eval_tta = 1 if args.smoke else 4
    base_row, base_maps = eval_zero_shot_locked(base_model, "baseline_2scroll", eval_841, eval_1447, ls_nets, stride=eval_stride, tta=eval_tta, device=device)
    results["phase3_zero_shot_eval"]["baseline_2scroll"] = base_row
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    s3_upload(s3, args.bucket, f"{args.s3_prefix}/outputs/results.json", out_dir / "results.json")

    # =========================================================================
    # PHASE 2: Controlled 3-Arm Multi-Scroll Training with Full Throughput Telemetry
    # =========================================================================
    steps = 12 if args.smoke else args.steps
    log_every = 4 if args.smoke else 250
    arms = [
        ("donor_only_cont", None),
        ("raw_conf_4scroll", "raw_conf"),
        ("greek_prior_4scroll", "greek_prior"),
    ]
    eval_maps_w58 = {"baseline_2scroll": base_maps["PHerc1447_w058"]}

    for arm_name, mask_key in arms:
        print(f"\n================ PHASE 2 ARM: [{arm_name}] ({steps} steps, batch={args.batch}, lr={args.lr}) ================", flush=True)
        torch.manual_seed(args.seed + 700)
        np.random.seed(args.seed + 700)
        rng = np.random.default_rng(args.seed + 700)

        model = ResUNetHybridSeg().to(device)
        model.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True))
        ema = copy.deepcopy(model).eval()
        for q in ema.parameters():
            q.requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
        warmup = max(1, int(0.05 * steps))
        def lr_lam(st):
            if st < warmup:
                return 0.1 + 0.9 * (st + 1) / warmup
            prog = (st - warmup) / max(1, steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lam)

        t_arm0 = time.monotonic()
        data_ms_acc = gpu_ms_acc = n_acc = 0.0
        arm_logs = []

        for step in range(1, steps + 1):
            model.train()
            td0 = time.monotonic()
            if mask_key is None:
                x_don, y_don = sample_donor_batch(donor_ct, donor_mask, donor_scroll, donor_is_bare, donor_anchors, args.batch, rng, device, bare_frac=0.25)
                x_ps = y_ps = None
            else:
                half = args.batch // 2
                x_don, y_don = sample_donor_batch(donor_ct, donor_mask, donor_scroll, donor_is_bare, donor_anchors, half, rng, device, bare_frac=0.25)
                x_ps, y_ps = sample_pseudo_batch(scroll_bank, mask_key, args.batch - half, rng, device)
            torch.cuda.synchronize()
            td = (time.monotonic() - td0) * 1000.0

            tg0 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l_don = central96_hardneg_bce_dice(model(x_don), y_don)
                if x_ps is not None:
                    l_ps = central96_hardneg_bce_dice(model(x_ps), y_ps)
                    loss = 0.5 * l_don + 0.5 * l_ps
                else:
                    l_ps = l_don * 0.0
                    loss = l_don
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            decay = min(0.997, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)
            torch.cuda.synchronize()
            tg = (time.monotonic() - tg0) * 1000.0

            data_ms_acc += td
            gpu_ms_acc += tg
            n_acc += 1.0

            if step % log_every == 0 or step == steps:
                avg_d = data_ms_acc / n_acc
                avg_g = gpu_ms_acc / n_acc
                crops_s = args.batch / max((avg_d + avg_g) / 1000.0, 1e-4)
                eta_m = (steps - step) * (avg_d + avg_g) / 60000.0
                vram_mb = torch.cuda.max_memory_allocated() / 1e6
                rec = {
                    "step": step,
                    "loss_don": round(float(l_don.item()), 4),
                    "loss_ps": round(float(l_ps.item()), 4),
                    "t_data_ms": round(avg_d, 1),
                    "t_gpu_ms": round(avg_g, 1),
                    "crops_per_s": round(crops_s, 1),
                    "vram_mb": round(vram_mb, 0),
                }
                arm_logs.append(rec)
                print(
                    f"  [{arm_name:20s}] step={step:4d}/{steps} l_don={rec['loss_don']:.3f} l_ps={rec['loss_ps']:.3f} | "
                    f"data={avg_d:.0f}ms gpu={avg_g:.0f}ms ({crops_s:.0f} crops/s, VRAM={vram_mb:.0f}MB) ETA={eta_m:.1f}m",
                    flush=True,
                )
                data_ms_acc = gpu_ms_acc = n_acc = 0.0

        t_train = time.monotonic() - t_arm0
        ckpt_fp = out_dir / f"{arm_name}_ema.pt"
        torch.save(ema.state_dict(), ckpt_fp)
        s3_upload(s3, args.bucket, f"{args.s3_prefix}/outputs/{ckpt_fp.name}", ckpt_fp)

        row, w_maps = eval_zero_shot_locked(ema, arm_name, eval_841, eval_1447, ls_nets, stride=eval_stride, tta=eval_tta, device=device)
        eval_maps_w58[arm_name] = w_maps["PHerc1447_w058"]
        results["phase2_training_audit"][arm_name] = {"train_sec": round(t_train, 1), "logs": arm_logs}
        results["phase3_zero_shot_eval"][arm_name] = row
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        s3_upload(s3, args.bucket, f"{args.s3_prefix}/outputs/results.json", out_dir / "results.json")

        del model, ema, opt
        torch.cuda.empty_cache()

    # Final visual comparison on unseen PHerc. 1447 w058 (<500 KB JPEG)
    w58 = eval_1447[0]
    m = w58["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 360), min(m.shape[0], cy + 360)
    x0, x1 = max(0, cx - 950), min(m.shape[1], cx + 950)
    rows = [("Ground-Truth Ink (unseen PHerc. 1447 w058)", w58["ink"][y0:y1, x0:x1].astype(float), "gray")]
    for k in ("baseline_2scroll", "donor_only_cont", "raw_conf_4scroll", "greek_prior_4scroll"):
        r = results["phase3_zero_shot_eval"][k]
        r58 = r["PHerc1447_w058"]
        rows.append((f"{k} | Macro={r['macro_ap']:.3f} | w058={r58['ap']:.3f}/{r58['auc']:.3f} bare={r58['bare_mean_prob']:.2f} (+G={r58['plus_greek_pure_ap']:.3f})", eval_maps_w58[k][y0:y1, x0:x1], "magma"))
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 3.0 * len(rows)), facecolor="white")
    for ax, (title, im, cm) in zip(axes, rows):
        ax.imshow(im, cmap=cm, vmin=0, vmax=1)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    ev_jpg = out_dir / "audit_zero_shot_eval.jpg"
    fig.savefig(ev_jpg, bbox_inches="tight", dpi=105)
    plt.close(fig)
    s3_upload(s3, args.bucket, f"{args.s3_prefix}/outputs/audit_zero_shot_eval.jpg", ev_jpg)

    results["total_job_sec"] = round(time.monotonic() - t_job, 1)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    s3_upload(s3, args.bucket, f"{args.s3_prefix}/outputs/results.json", out_dir / "results.json")
    print(f"\n=== JOB COMPLETE in {results['total_job_sec']/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
