"""Experiments #1 & #2: 3D-ResUNet self-supervised pretraining gate (10% & 100% labels) + RoPE-SwiGLU attention ablation + scale."""

import argparse
import copy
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/foundation"))

from dinovol_resunet_exp import ResBlock2d, ResBlock3d, central96_bce_dice
from plane_scale_corpus import OUT as SCALE_CORPUS
from plane_scale_train import write_json
from plane_ssl import init
from wide_dense_adapt import load_pherc1447_winding, load_supervised_studio_tiles, prepare_tile_inputs_16
from wide_dense_converge import split_train_val_tiles
from wide_dense_pretrain import EXCLUDED_SCROLLS, STUDIO, TRAIN_SCROLLS

OUT = ROOT / "outputs/foundation/resunet_pretrain_gate"


# --- Modern ViT / DINO-inspired building blocks (2D RoPE + SwiGLU + Pre-LN) ---
class RoPE2D(nn.Module):
    """Resolution-agnostic 2D rotary positional embeddings for arbitrary HxW token grids."""

    def __init__(self, head_dim, theta=10000.0):
        super().__init__()
        assert head_dim % 4 == 0
        half = head_dim // 2
        inv = 1.0 / (theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, h, w, device, dtype):
        fy = torch.arange(h, device=device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        fx = torch.arange(w, device=device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        gy = fy[:, None, :].expand(h, w, -1)
        gx = fx[None, :, :].expand(h, w, -1)
        ang = torch.cat([gy, gx], dim=-1).reshape(h * w, -1)  # (N, head_dim/2)
        return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x, cos, sin):
    # x: (B, heads, N, head_dim); cos/sin: (N, head_dim/2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos[None, None]
    s = sin[None, None]
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.flatten(-2)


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
        a, b_gate = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(a) * b_gate)
        return x


class ResUNetHybridEncoder(nn.Module):
    """Multiscale 3D->2D ResUNet encoder with optional 2D-RoPE SwiGLU Attention bottleneck."""

    def __init__(self, ch=(24, 48, 96, 192), bot_w=320, use_attn=True, attn_layers=2, heads=8):
        super().__init__()
        c0, c1, c2, c3 = ch
        self.ch = ch
        self.bot_w = bot_w
        self.use_attn = use_attn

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

        if use_attn:
            self.bot_blocks = nn.ModuleList([RoPESwiGLUBlock(bot_w, heads=heads) for _ in range(attn_layers)])
            self.bot_norm = nn.LayerNorm(bot_w)
        else:
            # Parameter-matched pure convolutional bottleneck for clean ablation!
            self.bot_conv = nn.Sequential(ResBlock2d(bot_w, bot_w), ResBlock2d(bot_w, bot_w))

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
        bot = self.bot_p(f3.reshape(b, -1, h // 8, w // 8))
        if self.use_attn:
            bh, bw = bot.shape[-2], bot.shape[-1]
            tok = bot.flatten(2).transpose(1, 2)
            for blk in self.bot_blocks:
                tok = blk(tok, bh, bw)
            tok = self.bot_norm(tok)
            u3 = tok.transpose(1, 2).reshape(b, self.bot_w, bh, bw)
        else:
            u3 = self.bot_conv(bot)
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
    def __init__(self, ch=(24, 48, 96, 192), bot_w=320, use_attn=True, attn_layers=2, heads=8):
        super().__init__()
        self.encoder = ResUNetHybridEncoder(ch=ch, bot_w=bot_w, use_attn=use_attn, attn_layers=attn_layers, heads=heads)
        self.decoder = ResUNetHybridDecoder(ch=ch, bot_w=bot_w, out_ch=1)

    def forward(self, x):
        return self.decoder(*self.encoder(x))[:, 0]


# --- Stage 1: 3D-ResUNet Self-Supervised Pretraining (3D Masked-Slab Inpainting + EMA Latent Distillation) ---
class Unlabeled128Bank:
    """21 unlabeled coarse raw-CT scrolls (excl. 0841/1447/1451) + unlabeled PHerc0814/0009B surface tiles."""

    def __init__(self, max_surface_tiles=400, device="cuda"):
        self.device = torch.device(device)
        audit = json.loads((SCALE_CORPUS / "audit.json").read_text())["scrolls"]
        self.cart_chunks, self.cart_pitches, self.cart_q10, self.cart_iqr = [], [], [], []
        self.cart_by_scroll = [[], []]
        for stem, meta in sorted(audit.items()):
            if meta["pitch_um"] < 7.0 or any(stem.startswith(ex) for ex in EXCLUDED_SCROLLS):
                continue
            with np.load(SCALE_CORPUS / f"{stem}.npz") as d:
                raw, lengths, shapes = d["ct"], d["lengths"], d["shapes"]
                sub = raw[:: max(1, len(raw) // 100000)].astype(np.float32)
                q10, q90 = np.quantile(sub, [0.10, 0.90])
                iqr = max(float(q90 - q10), 15.0)
                offsets = np.r_[0, np.cumsum(lengths[:-1])]
                tr, va = [], []
                for ci in range(len(shapes)):
                    s = tuple(int(v) for v in shapes[ci])
                    if min(s) < 88:
                        continue
                    idx = len(self.cart_chunks)
                    self.cart_chunks.append(raw[offsets[ci] : offsets[ci] + lengths[ci]].reshape(s))
                    self.cart_pitches.append(float(meta["pitch_um"]))
                    self.cart_q10.append(float(q10))
                    self.cart_iqr.append(iqr)
                    (va if ci % 6 == 0 else tr).append(idx)
                if tr:
                    self.cart_by_scroll[0].append(tr)
                if va:
                    self.cart_by_scroll[1].append(va)

        # Unlabeled surface tiles from training scrolls ONLY (zero labels used!)
        rng = np.random.default_rng(54321)
        self.surf_tiles = [[], []]
        per_scroll = max_surface_tiles // len(TRAIN_SCROLLS)
        for scroll in TRAIN_SCROLLS:
            ds_list = []
            for d in sorted(STUDIO.iterdir()):
                if not (d / "ct-tiles.npy").exists():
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
                take = min(max(3, per_scroll // max(1, len(ds_list) // 2)), len(ct), per_scroll - loaded)
                for p in rng.choice(len(ct), size=take, replace=False):
                    tile = np.asarray(ct[p], dtype=np.uint8)
                    if (tile > 0).mean() < 0.25:
                        continue
                    t_chw = np.ascontiguousarray(tile.transpose(2, 0, 1))
                    q10, q90 = np.quantile(t_chw[:, ::4, ::4].astype(np.float32), [0.10, 0.90])
                    self.surf_tiles[int(di % 8 == 0)].append((t_chw, float(q10), max(float(q90 - q10), 15.0)))
                    loaded += 1
        print(f"Pretrain bank: {len(self.cart_chunks)} Cartesian chunks ({len(self.cart_by_scroll[0])} scrolls) + {len(self.surf_tiles[0])}/{len(self.surf_tiles[1])} surf tiles", flush=True)
        # 16 x 128 x 128 physical grid at 9.36 um (clamped cleanly inside chunk via border padding)
        z_um = (np.arange(16, dtype=np.float32) - 8.0) * 9.36
        xy_um = (np.arange(128, dtype=np.float32) - 63.5) * 9.36
        zz, yy, xx = np.meshgrid(z_um, xy_um, xy_um, indexing="ij")
        self.cart_grid_um = torch.from_numpy(np.stack((xx, yy, zz), -1).reshape(-1, 3)).to(self.device)

    @torch.no_grad()
    def sample_batch(self, batch_size, valid, rng):
        n_surf = batch_size // 2
        n_cart = batch_size - n_surf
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
        x_s = prepare_tile_inputs_16(raw_s, torch.from_numpy(q10s).to(self.device), torch.from_numpy(iqrs).to(self.device))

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
        x_c = prepare_tile_inputs_16(raw_c, q10_c, iqr_c)
        return torch.cat((x_s, x_c), dim=0)  # (B, 2, 16, 128, 128)


def mask_3d_blocks(b, device, ratio=0.45):
    """Create contiguous 2D column masks on 16x16 grid upsampled to 128x128 + occasional depth-slice masks."""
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
    m128 = F.interpolate(m16.float(), size=(128, 128), mode="nearest")  # (B, 1, 128, 128)
    # Also randomly hide 2 depth planes on visible pixels so 3D convs learn strong cross-depth interpolation
    dz = (torch.rand(b, 16, 1, 1, device=device) < 0.15).float()
    mask_3d = torch.clamp(m128.unsqueeze(1) + dz.unsqueeze(1), 0.0, 1.0)  # (B, 1, 16, 128, 128)
    return m16.float(), mask_3d


def pretrain_resunet_hybrid(steps=5000, batch_size=16, lr=5e-4, seed=31):
    """Pretrain the exact ResUNetHybridEncoder with 3D masked-volume inpainting + EMA latent distillation."""
    ckpt_path = OUT / f"pretrained_encoder_{steps}.pt"
    if ckpt_path.exists():
        print(f"Reusing existing pretrained encoder: {ckpt_path}", flush=True)
        return ckpt_path

    print(f"\n=== EXPERIMENT #1 STAGE A: 3D-ResUNet Self-Supervised Pretraining ({steps} steps) ===", flush=True)
    init(seed)
    bank = Unlabeled128Bank(device="cuda")
    enc = ResUNetHybridEncoder(ch=(24, 48, 96, 192), bot_w=320, use_attn=True).cuda()
    ema_enc = copy.deepcopy(enc).eval().requires_grad_(False)
    # Reconstruction decoder predicts all 16 normalized slices + 4 calibrated density summary channels = 20 ch
    recon_dec = ResUNetHybridDecoder(ch=(24, 48, 96, 192), bot_w=320, out_ch=20).cuda()
    lat_pred = nn.Sequential(nn.Conv2d(320, 320, 1), nn.GELU(), nn.Conv2d(320, 320, 1)).cuda()

    params = list(enc.parameters()) + list(recon_dec.parameters()) + list(lat_pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.02, fused=True)
    warmup = 400
    rng = np.random.default_rng(seed)

    rng_v = np.random.default_rng(73917)
    val_batches = [bank.sample_batch(batch_size, True, rng_v).cpu() for _ in range(10)]

    t0 = time.monotonic()
    history = []
    acc_r, acc_l = [], []
    for step in range(1, steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        opt.param_groups[0]["lr"] = lr * scale

        x_clean = bank.sample_batch(batch_size, False, rng)  # (B, 2, 16, 128, 128)
        m16, m3d = mask_3d_blocks(batch_size, x_clean.device, ratio=0.45)
        x_masked = x_clean * (1.0 - m3d) + 0.08 * torch.randn_like(x_clean)

        # Target: 16 clean texture slices + 4 calibrated depth-band summaries
        cal = x_clean[:, 1]  # (B, 16, 128, 128)
        cal4 = torch.stack([cal[:, 0:4].mean(1), cal[:, 4:8].mean(1), cal[:, 8:12].mean(1), cal[:, 12:16].mean(1)], dim=1)
        tgt20 = torch.cat([x_clean[:, 0], cal4], dim=1)  # (B, 20, 128, 128)

        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            _, _, _, t_bot = ema_enc(x_clean)
            t_bot = F.layer_norm(t_bot.float(), (t_bot.shape[1], t_bot.shape[2], t_bot.shape[3]))

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            s0, s1, s2, u3 = enc(x_masked)
            pred20 = recon_dec(s0, s1, s2, u3)
            # Masked + visible hybrid reconstruction loss
            err = F.smooth_l1_loss(pred20, tgt20, beta=0.2, reduction="none")
            m20 = torch.cat([m3d[:, 0], m16.repeat_interleave(8, 2).repeat_interleave(8, 3).expand(-1, 4, -1, -1)], dim=1)
            l_mask = (err * m20).sum() / m20.sum().clamp_min(1.0)
            l_vis = (err * (1.0 - m20)).sum() / (1.0 - m20).sum().clamp_min(1.0)
            loss_rec = 0.80 * l_mask + 0.20 * l_vis

            # EMA latent distillation on masked 16x16 bottleneck tokens (I-JEPA style!)
            p_bot = lat_pred(u3).float()
            p_bot = F.layer_norm(p_bot, (p_bot.shape[1], p_bot.shape[2], p_bot.shape[3]))
            l_lat = ((F.smooth_l1_loss(p_bot, t_bot, beta=0.2, reduction="none") * m16).sum() / (m16.sum().clamp_min(1.0) * 320.0))
            loss = loss_rec + 0.5 * l_lat

        loss.backward()
        nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()

        # EMA teacher update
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
                    vm16, vm3d = mask_3d_blocks(len(vx), vx.device, ratio=0.45)
                    vcal = vx[:, 1]
                    vcal4 = torch.stack([vcal[:, 0:4].mean(1), vcal[:, 4:8].mean(1), vcal[:, 8:12].mean(1), vcal[:, 12:16].mean(1)], dim=1)
                    vtgt = torch.cat([vx[:, 0], vcal4], dim=1)
                    with torch.autocast("cuda", torch.bfloat16):
                        vp = recon_dec(*enc(vx * (1.0 - vm3d)))
                        vr.append(float(F.smooth_l1_loss(vp, vtgt, beta=0.2)))
            enc.train(); recon_dec.train()
            row = {"step": step, "sec": round(time.monotonic() - t0, 1), "tr_rec": float(np.mean(acc_r)), "tr_lat": float(np.mean(acc_l)), "val_rec": float(np.mean(vr))}
            history.append(row)
            acc_r.clear(); acc_l.clear()
            print(f"  [Pretrain] step={step:5d}/{steps} ({row['sec']:5.1f}s) tr_rec={row['tr_rec']:.4f} tr_lat={row['tr_lat']:.4f} val_rec={row['val_rec']:.4f}", flush=True)

    torch.save(enc.state_dict(), ckpt_path)
    write_json(OUT / "pretrain_history.json", history)
    return ckpt_path


# --- Stage 2: Downstream Fine-Tuning & Architecture/Scale Gate ---
def sample_batch_128_raw(train_items, batch_size, rng, device, augment=True):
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
        q10s[i, 0, 0, 0], iqrs[i, 0, 0, 0] = it["q10"], it["iqr"]

    ct_t = torch.from_numpy(raw184).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab184).to(device, dtype=torch.float32)
    q10_t, iqr_t = torch.from_numpy(q10s).to(device), torch.from_numpy(iqrs).to(device)

    if augment:
        angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=batch_size), device=device, dtype=torch.float32)
        fh = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
        fv = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
    else:
        angles = torch.zeros(batch_size, device=device)
        fh = torch.zeros(batch_size, device=device, dtype=torch.bool)
        fv = torch.zeros(batch_size, device=device, dtype=torch.bool)

    scale = 128.0 / 184.0
    c, s = torch.cos(angles) * scale, torch.sin(angles) * scale
    sx, sy = torch.where(fh, -1.0, 1.0), torch.where(fv, -1.0, 1.0)
    theta = torch.zeros(batch_size, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c * sx, -s * sy, s * sx, c * sy
    grid = F.affine_grid(theta, (batch_size, 1, 128, 128), align_corners=False)

    ct128 = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    lb128 = F.grid_sample(lb_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()

    if augment:
        shifts = rng.integers(-2, 3, size=batch_size)
        zb = torch.arange(16, device=device)
        for i, sh in enumerate(shifts):
            if sh != 0:
                ct128[i] = ct128[i, (zb + int(sh)).clamp(0, 15)]
        gain = torch.as_tensor(rng.uniform(0.80, 1.20, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        bias = torch.as_tensor(rng.uniform(-14.0, 14.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        ct128 = (ct128 * gain + bias + torch.randn_like(ct128) * 3.0).clamp(0.0, 255.0)

    return prepare_tile_inputs_16(ct128, q10_t, iqr_t), lb128


@torch.inference_mode()
def infer_canvas_128(model, ct_16hw, q10, iqr, stride=64, batch_size=32, device="cuda"):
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
    win[8:120] = np.hanning(112).astype(np.float32) + 1e-3
    win2d = np.outer(win, win)
    acc = np.zeros((hp, wp), dtype=np.float32)
    wgt = np.zeros((hp, wp), dtype=np.float32)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        bc = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 128, x : x + 128] for y, x in bc]).astype(np.float32)
        x_in = prepare_tile_inputs_16(torch.from_numpy(arr).to(device), q10, iqr)
        pred = torch.zeros((len(bc), 128, 128), device=device, dtype=torch.float32)
        for krot in (0, 1):
            xr = x_in.rot90(krot, (-2, -1)) if krot else x_in
            with torch.autocast("cuda", torch.bfloat16):
                p = model(xr).float()
            pred += (p.rot90(-krot, (-2, -1)) if krot else p) * 0.5
        for (y, x), p in zip(bc, pred.cpu().numpy(), strict=True):
            acc[y : y + 128, x : x + 128] += p * win2d
            wgt[y : y + 128, x : x + 128] += win2d
    return (acc / np.maximum(wgt, 1e-6))[pad : pad + h, pad : pad + w]


def train_and_eval_arm(name, ch, bot_w, use_attn, pretrain_ckpt, train_items, val_batches, eval_841, eval_1447, steps, batch_size=16, lr=3e-4, device="cuda"):
    print(f"\n=== ARM: {name} (ch={ch}, bot_w={bot_w}, attn={use_attn}, pretrain={pretrain_ckpt is not None}, n_tiles={len(train_items)}, steps={steps}) ===", flush=True)
    init(31)
    model = ResUNetHybridSeg(ch=ch, bot_w=bot_w, use_attn=use_attn).to(device)
    if pretrain_ckpt is not None:
        model.encoder.load_state_dict(torch.load(pretrain_ckpt, map_location="cpu", weights_only=True))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if pretrain_ckpt is not None:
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
    check_every = 1000 if steps >= 5000 else 500

    for step in range(1, steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g, blr in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = blr * scale
        model.train()
        x, lb = sample_batch_128_raw(train_items, batch_size, rng, device, augment=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = central96_bce_dice(model(x), lb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        tr_acc.append(float(loss.detach()))

        if step % check_every == 0 or step == steps:
            model.eval()
            tr_m = float(np.mean(tr_acc)); tr_acc.clear()
            with torch.inference_mode():
                vl = [float(central96_bce_dice(model(vx.cuda()), vlb.cuda())) for vx, vlb in val_batches]
            val_m = float(np.mean(vl))
            elapsed = time.monotonic() - t0
            history.append({"step": step, "sec": round(elapsed, 1), "train": tr_m, "donor_val": val_m})
            if val_m < best_val:
                best_val, best_step = val_m, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{name:26s}] step={step:5d}/{steps} ({elapsed:5.1f}s) tr={tr_m:.4f} val={val_m:.4f} (best={best_val:.4f}@{best_step})", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), OUT / f"{name}_best.pt")

    # Zero-shot evaluation on unseen PHerc0841 & PHerc1447 (w058 + w060, fwd + rev null)
    p841, t841 = [], []
    for it in eval_841:
        pm = infer_canvas_128(model, it["ct"], it["q10"], it["iqr"], stride=64)
        m = it["mask"] > 0
        p841.append(pm[m]); t841.append(it["mask"][m] == 2)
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
        pm = infer_canvas_128(model, w_item["ct"], w_item["q10"], w_item["iqr"], stride=64)
        pm_r = infer_canvas_128(model, w_item["ct"][::-1].copy(), w_item["q10"], w_item["iqr"], stride=64)
        m = w_item["mask"]
        res[w_item["name"]] = {
            "ap": float(average_precision_score(w_item["ink"][m], pm[m])),
            "auc": float(roc_auc_score(w_item["ink"][m], pm[m])),
            "rev_auc_null": float(roc_auc_score(w_item["ink"][m], pm_r[m])),
        }
        if w_item["name"] == "PHerc1447_w058":
            viz_w058 = pm
    print(
        f"  RESULT [{name:26s}] params={n_params/1e6:4.1f}M @{best_step:5d} | "
        f"841 AP={res['PHerc0841']['ap']:.3f} AUC={res['PHerc0841']['auc']:.3f} | "
        f"w058 AP={res['PHerc1447_w058']['ap']:.3f} AUC={res['PHerc1447_w058']['auc']:.3f} (rev={res['PHerc1447_w058']['rev_auc_null']:.3f}) | "
        f"w060 AP={res['PHerc1447_w060']['ap']:.3f} AUC={res['PHerc1447_w060']['auc']:.3f} (rev={res['PHerc1447_w060']['rev_auc_null']:.3f})",
        flush=True,
    )
    return res, viz_w058


def plot_gate_summary(results, w058_item, viz_maps):
    arms = list(results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), facecolor="white", dpi=130)
    x = np.arange(len(arms))
    w = 0.25
    for i, (key, lbl, col) in enumerate([("PHerc0841", "PHerc0841", "tab:blue"), ("PHerc1447_w058", "1447 w058", "tab:orange"), ("PHerc1447_w060", "1447 w060", "tab:green")]):
        axes[0].bar(x + (i - 1) * w, [results[a][key]["auc"] for a in arms], w, label=lbl, color=col)
        axes[1].bar(x + (i - 1) * w, [results[a][key]["ap"] for a in arms], w, label=lbl, color=col)
    for ax, title, yl in [(axes[0], "Zero-Shot Unseen-Scroll ROC-AUC", "ROC-AUC"), (axes[1], "Zero-Shot Unseen-Scroll Average Precision", "AP")]:
        ax.set_xticks(x); ax.set_xticklabels(arms, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel(yl); ax.set_title(title); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.5)
    axes[0].set_ylim(0.50, 0.90); axes[1].set_ylim(0.25, 0.78)
    fig.suptitle("Experiments #1 & #2: 3D-ResUNet Pretraining Gate (10% & 100%) + RoPE-Attention Ablation + Scaling", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "gate_summary.png", bbox_inches="tight")
    plt.close(fig)

    # Visual comparison on PHerc1447 w058
    m = w058_item["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 384), min(m.shape[0], cy + 384)
    x0, x1 = max(0, cx - 640), min(m.shape[1], cx + 640)
    show = ["scratch_base_10pct", "pretrained_base_10pct", "scratch_pure_resunet_100pct", "scratch_base_100pct", "pretrained_base_100pct", "scratch_scaled_100pct"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.5), dpi=130, facecolor="white")
    axes[0, 0].imshow(w058_item["ct"][6, y0:y1, x0:x1], cmap="gray"); axes[0, 0].set_title("Raw CT (w058)"); axes[0, 0].axis("off")
    axes[1, 0].imshow(w058_item["ink"][y0:y1, x0:x1].astype(float), cmap="gray"); axes[1, 0].set_title("Ground Truth (w058)"); axes[1, 0].axis("off")
    slots = [axes[0, 1], axes[0, 2], axes[0, 3], axes[1, 1], axes[1, 2], axes[1, 3]]
    for ax, k in zip(slots, show):
        if k in viz_maps and viz_maps[k] is not None:
            r = results[k]["PHerc1447_w058"]
            prob = 1.0 / (1.0 + np.exp(-np.clip(viz_maps[k][y0:y1, x0:x1], -10, 10)))
            ax.imshow(prob, cmap="magma", vmin=0, vmax=1)
            ax.set_title(f"{k}\nAUC={r['auc']:.3f} AP={r['ap']:.3f} (rev={r['rev_auc_null']:.2f})", fontsize=9)
        ax.axis("off")
    fig.suptitle("Experiments #1 & #2: Zero-Shot Unseen PHerc. 1447 w058 Predictions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "gate_w058_maps.png", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrain-steps", type=int, default=5000)
    p.add_argument("--steps-10pct", type=int, default=3000)
    p.add_argument("--steps-100pct", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    # 1) Pretrain the exact 10.9M ResUNetHybridEncoder on 21 unlabeled scrolls + unlabeled donor surfaces
    ckpt = pretrain_resunet_hybrid(steps=args.pretrain_steps, batch_size=args.batch)

    # 2) Load larger donor pool (up to 600 supervised mixed tiles per scroll -> ~1,200 tiles!) + unseen test scrolls
    print("\nLoading expanded donor pool (up to 600 tiles/scroll) + unseen PHerc0841 & PHerc1447...", flush=True)
    all_donors = load_supervised_studio_tiles(TRAIN_SCROLLS, max_tiles_per_scroll=600, seed=42)
    for it in all_donors:
        has_sup = (it["mask"] > 0).reshape(32, 16, 32, 16).any((1, 3))
        ys, xs = np.nonzero(has_sup[6:26, 6:26])
        if len(ys) > 0:
            it["anchors"] = np.stack(((ys + 6) * 16 + 8, (xs + 6) * 16 + 8), axis=-1)
    train_full, val_items = split_train_val_tiles(all_donors, val_frac=0.12)

    # Build strict 10% dataset-level low-label subset (10% of datasets per donor scroll!)
    by_sc_ds = {}
    for it in train_full:
        by_sc_ds.setdefault(it["scroll"], set()).add(it["dataset"])
    keep_10 = set()
    for sc, dss in sorted(by_sc_ds.items()):
        ordered = sorted(dss)
        keep_10.update(ordered[: max(3, int(round(len(ordered) * 0.10)))])
    train_10pct = [it for it in train_full if it["dataset"] in keep_10]
    print(f"Donor pools: 100%={len(train_full)} tiles, 10%={len(train_10pct)} tiles (across {len(keep_10)} datasets), val={len(val_items)} tiles", flush=True)

    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_winding("w058"), load_pherc1447_winding("w060")]

    # Fixed donor-val batches shared across all 6 arms
    rng_v = np.random.default_rng(9991)
    val_batches = [tuple(t.cpu() for t in sample_batch_128_raw(val_items, args.batch, rng_v, "cuda", augment=False)) for _ in range(16)]

    # 3) Run all 6 controlled arms
    arms = [
        ("scratch_base_10pct", (24, 48, 96, 192), 320, True, None, train_10pct, args.steps_10pct),
        ("pretrained_base_10pct", (24, 48, 96, 192), 320, True, ckpt, train_10pct, args.steps_10pct),
        ("scratch_pure_resunet_100pct", (24, 48, 96, 192), 320, False, None, train_full, args.steps_100pct),
        ("scratch_base_100pct", (24, 48, 96, 192), 320, True, None, train_full, args.steps_100pct),
        ("pretrained_base_100pct", (24, 48, 96, 192), 320, True, ckpt, train_full, args.steps_100pct),
        ("scratch_scaled_100pct", (32, 64, 128, 256), 384, True, None, train_full, args.steps_100pct),
    ]
    results, viz_maps = {}, {}
    for name, ch, bot_w, use_attn, p_ckpt, tr_pool, st in arms:
        res, vm = train_and_eval_arm(name, ch, bot_w, use_attn, p_ckpt, tr_pool, val_batches, eval_841, eval_1447, steps=st, batch_size=args.batch)
        results[name] = res
        viz_maps[name] = vm
        write_json(OUT / "gate_results.json", results)

    plot_gate_summary(results, eval_1447[0], viz_maps)
    print(f"\nAll #1 & #2 gate experiments complete! Saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
