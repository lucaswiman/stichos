"""Hypothesis (1) Transductive Multi-Scroll 3D SSL + Depth-Jittered SFT Gate.

Per updated AGENTS.md:
- Unlabeled raw CT from target/held-out scrolls (PHerc1447, PHerc0841) IS allowed for
  self-supervised pretraining and transductive domain alignment (zero target ink labels!).
- Held-out test scroll INK LABELS (PHerc0841, PHerc1447, PHerc1451) are NEVER touched
  during SSL pretraining, supervised fine-tuning, or checkpoint selection.

Upgrades over inductive h1_surface_ssl_gate.py (which lost -0.029 AP on Seed 0):
  1. 10-scroll Transductive SSL bank (50% target scrolls PHerc1447 + PHerc0841 raw CT,
     50% 8 other unrolled scrolls PHerc0139/0172/0211/0343/MAN5/MANbp/0814/0009B).
  2. Depth-jitter augmentation (+-4 planes) in BOTH SSL and SFT (directly addressing
     Claude's finding that w060 sits ~4 planes deeper and sheets wander +-2 planes).
  3. Depth- & contrast-invariant SimSiam self-distillation alongside masked high-pass
     central-surface reconstruction (prevents pure papyrus-fiber memorization).
  4. Differential encoder LR (0.4x) + 10% warmup during SFT, plus a Joint Transductive
     SSL Anchor arm (0.15 * L_ssl on unlabeled target+all CT during donor SFT) to prevent
     catastrophic forgetting of the target scroll distribution.
  5. Auditable per-step telemetry (data_ms, gpu_ms, crops/s, VRAM, ETA) + paired
     block-bootstrap 95% CIs (code/foundation/bootstrap_ci.py) on locked pixels +
     ensemble deltas vs argus256tta.
  6. Supports gradient accumulation (--micro-batch) so it runs cleanly on both GB10
     and 8 GB RTX 4060 Ti (mcr.local, E-cores 16-27).
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

from resunet_hybrid_arch import ResUNetHybridDecoder, ResUNetHybridEncoder, ResUNetHybridSeg

OUT = ROOT / "outputs/foundation/h1_transductive_ssl"


def _write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def _init_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_mad_dz_16(ct_b16hw):
    """Per-crop robust MAD normalization + MAD-scaled signed dz (matches resunet_384_wholeletter.py)."""
    med = ct_b16hw.median(dim=-1, keepdim=True).values.median(dim=-2, keepdim=True).values.median(dim=-3, keepdim=True).values
    mad = (ct_b16hw - med).abs().mean(dim=(-3, -2, -1), keepdim=True).clamp_min(4.0)
    ch0 = ((ct_b16hw - med) / (1.4826 * mad)).clamp(-6.0, 6.0)
    dz = torch.zeros_like(ch0)
    dz[:, 1:-1] = 0.5 * (ch0[:, 2:] - ch0[:, :-2])
    dz[:, 0] = ch0[:, 1] - ch0[:, 0]
    dz[:, -1] = ch0[:, -1] - ch0[:, -2]
    return torch.stack((ch0, dz.clamp(-6.0, 6.0)), dim=1)


def make_central_surface_mask_128(b, device, ratio=0.45):
    """Mask ~ratio of 16x16 spatial blocks (8x8px each) ONLY on central writing-interface planes z=4..11."""
    m16 = torch.zeros(b, 1, 16, 16, dtype=torch.bool, device=device)
    yy = torch.arange(16, device=device)[None, :, None]
    xx = torch.arange(16, device=device)[None, None, :]
    target = int(round(256 * ratio))
    for _ in range(18):
        bh = torch.randint(2, 5, (b,), device=device)
        bw = torch.randint(2, 5, (b,), device=device)
        y0 = (torch.rand(b, device=device) * (16 - bh + 1)).long()
        x0 = (torch.rand(b, device=device) * (16 - bw + 1)).long()
        box = (yy >= y0[:, None, None]) & (yy < (y0 + bh)[:, None, None]) & (xx >= x0[:, None, None]) & (xx < (x0 + bw)[:, None, None])
        need = m16.flatten(1).sum(1) < target
        m16 = torch.where(need[:, None, None, None], m16 | box[:, None], m16)
    m128 = F.interpolate(m16.float(), size=(128, 128), mode="nearest")
    z_mask = torch.zeros(1, 1, 16, 1, 1, device=device)
    z_mask[:, :, 4:12] = 1.0
    return m128[:, None] * z_mask


def central96_hardneg_bce_dice(logits, labels):
    """Central 96x96 ([16:112]) supervision with hard-negative clutter suppression on bare papyrus (1 + 2*p^2)."""
    lg = logits[:, 16:112, 16:112]
    lb = labels[:, 16:112, 16:112]
    sup = lb > 0
    if not sup.any():
        return lg.sum() * 0.0
    y = (lb == 2).float()
    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
    with torch.no_grad():
        p = torch.sigmoid(lg)
        w = torch.where(y > 0.5, torch.full_like(p, 2.0), 1.0 + 2.0 * p * p)
    l_bce = (bce * w * sup.float()).sum() / (w * sup.float()).sum().clamp_min(1.0)
    pr = torch.sigmoid(lg) * sup.float()
    yt = y * sup.float()
    inter = (pr * yt).sum(dim=(1, 2))
    denom = pr.sum(dim=(1, 2)) + yt.sum(dim=(1, 2))
    l_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return l_bce + 0.5 * l_dice


STUDIO = ROOT / "data/studio-training-data/donor-studio-resunet-scratch-20260926/prepared"
TRAIN_SCROLLS = ("PHerc0814", "PHerc0009B")

TARGET_CANVASES = [
    ("PHerc1447_w062", ROOT / "data/pherc1447_w062/ct96.npy", ROOT / "data/pherc1447_w062/valid96.npy"),
    ("PHerc1447_0702", ROOT / "data/pherc1447_0702/ct96.npy", ROOT / "data/pherc1447_0702/valid96.npy"),
    ("PHerc1447_w058_ct", ROOT / "data/pherc1447_ymn_w058/ct96.npy", ROOT / "data/pherc1447_ymn_w058/valid96.npy"),
    ("PHerc1447_w060_ct", ROOT / "data/pherc1447_ymn_w060/ct96.npy", ROOT / "data/pherc1447_ymn_w060/valid96.npy"),
    ("PHerc0841_w00_ct", ROOT / "data/pherc0841_w00/ct96.npy", ROOT / "data/pherc0841_w00/valid96.npy"),
]

OTHER_CANVASES = [
    ("PHerc0139", ROOT / "data/pherc0139_w034/ct96.npy", ROOT / "data/pherc0139_w034/valid96.npy"),
    ("PHerc0172", ROOT / "data/pherc0172_seg4/ct96.npy", ROOT / "data/pherc0172_seg4/valid96.npy"),
    ("PHerc0211", ROOT / "data/pherc0211_lines123/ct96.npy", ROOT / "data/pherc0211_lines123/valid96.npy"),
    ("PHerc0343", ROOT / "data/pherc0343_w047/ct96.npy", ROOT / "data/pherc0343_w047/valid96.npy"),
    ("MAN5", ROOT / "data/man5_MAN5_025901/ct96.npy", ROOT / "data/man5_MAN5_025901/valid96.npy"),
    ("MANbp_w0", ROOT / "data/manbp_w0_010446/ct96.npy", ROOT / "data/manbp_w0_010446/valid96.npy"),
    ("MANbp_w3", ROOT / "data/manbp_w3_211706/ct96.npy", ROOT / "data/manbp_w3_211706/valid96.npy"),
    ("MANbp_w4", ROOT / "data/manbp_w4/ct96.npy", ROOT / "data/manbp_w4/valid96.npy"),
]


class SimSiamHead(nn.Module):
    def __init__(self, dim=320, hid=320, out_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim, hid, bias=False),
            nn.BatchNorm1d(hid),
            nn.GELU(),
            nn.Linear(hid, out_dim, bias=False),
            nn.BatchNorm1d(out_dim, affine=False),
        )
        self.pred = nn.Sequential(
            nn.Linear(out_dim, hid // 2, bias=False),
            nn.BatchNorm1d(hid // 2),
            nn.GELU(),
            nn.Linear(hid // 2, out_dim),
        )

    def forward(self, u3):
        feat = u3.mean(dim=(-2, -1)).float()
        z = self.proj(feat)
        p = self.pred(z)
        return p, z.detach()


def _load_canvas_entry(name, ct_fp, val_fp):
    if not ct_fp.exists():
        return None
    ct = np.load(ct_fp, mmap_mode="r")
    h, w, _ = ct.shape
    va = (np.load(val_fp) > 0) if val_fp.exists() else (np.asarray(ct[:, :, 7]) > 5)
    centers = []
    for y in range(64, h - 64, 64):
        for x in range(64, w - 64, 64):
            if va[y - 64 : y + 64 : 8, x - 64 : x + 64 : 8].mean() >= 0.85:
                centers.append((y, x))
    if not centers:
        return None
    print(f"  SSL canvas {name:18s}: shape={ct.shape}, anchors={len(centers):,}", flush=True)
    return (name, ct, np.asarray(centers, dtype=np.int32))


class TransductiveSSLBank128:
    """10-scroll transductive unlabeled raw-CT bank (50% target scrolls PHerc1447+0841, 50% 8 other scrolls)."""

    def __init__(self, max_studio_per_scroll=1000, target_frac=0.50, device="cuda"):
        self.device = torch.device(device)
        self.target_frac = float(target_frac)
        self.target_canvases = [x for x in (_load_canvas_entry(*c) for c in TARGET_CANVASES) if x is not None]
        self.other_canvases = [x for x in (_load_canvas_entry(*c) for c in OTHER_CANVASES) if x is not None]

        rng = np.random.default_rng(88888)
        self.studio_by_scroll = {}
        for scroll in ("PHerc0814", "PHerc0009B", "PHerc0841"):
            tiles_out = []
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
            for d in ds_list:
                if len(tiles_out) >= max_studio_per_scroll:
                    break
                ct = np.load(d / "ct-tiles.npy", mmap_mode="r")
                take = min(max(8, max_studio_per_scroll // max(1, len(ds_list) // 2)), len(ct), max_studio_per_scroll - len(tiles_out))
                for p in rng.choice(len(ct), size=take, replace=False):
                    tile = np.asarray(ct[p], dtype=np.uint8)
                    if (tile > 5).mean() < 0.35:
                        continue
                    tiles_out.append(np.ascontiguousarray(tile.transpose(2, 0, 1)))
            if tiles_out:
                self.studio_by_scroll[scroll] = tiles_out
                print(f"  SSL studio {scroll:18s}: {len(tiles_out):,} unlabeled 512x512x16 tiles", flush=True)

        # Target sources: PHerc1447 windings + PHerc0841 w00 + PHerc0841 studio tiles (zero ink labels!)
        self.target_sources = [("tcanvas", i) for i in range(len(self.target_canvases))]
        if "PHerc0841" in self.studio_by_scroll:
            self.target_sources.append(("studio", "PHerc0841"))
            self.target_sources.append(("studio", "PHerc0841"))  # balance PHerc0841 vs 4 PHerc1447 windings

        # Other sources: PHerc0139/0172/0211/0343/MAN5/MANbp + PHerc0814/0009B studio tiles
        self.other_sources = [("ocanvas", i) for i in range(len(self.other_canvases))]
        for sc in ("PHerc0814", "PHerc0009B"):
            if sc in self.studio_by_scroll:
                self.other_sources.append(("studio", sc))

        print(
            f"  Transductive SSL bank ready: {len(self.target_sources)} target sources ({self.target_frac:.0%}) "
            f"+ {len(self.other_sources)} other-scroll sources ({1-self.target_frac:.0%})",
            flush=True,
        )

    @torch.no_grad()
    def sample_batch(self, batch_size, rng, depth_jitter=4):
        raw = np.empty((batch_size, 16, 128, 128), dtype=np.uint8)
        is_studio = np.zeros(batch_size, dtype=bool)
        for i in range(batch_size):
            use_target = rng.random() < self.target_frac
            pool_src = self.target_sources if use_target else self.other_sources
            kind, key = pool_src[int(rng.integers(len(pool_src)))]
            if kind in ("tcanvas", "ocanvas"):
                arr = self.target_canvases if kind == "tcanvas" else self.other_canvases
                _, ct, centers = arr[key]
                cy, cx = centers[int(rng.integers(len(centers)))]
                h, w, _ = ct.shape
                cy = int(np.clip(cy + rng.integers(-32, 33), 64, h - 64))
                cx = int(np.clip(cx + rng.integers(-32, 33), 64, w - 64))
                crop = np.asarray(ct[cy - 64 : cy + 64, cx - 64 : cx + 64], dtype=np.uint8).transpose(2, 0, 1)
            else:
                pool = self.studio_by_scroll[key]
                tile = pool[int(rng.integers(len(pool)))]
                y0 = int(rng.integers(0, 512 - 128 + 1))
                x0 = int(rng.integers(0, 512 - 128 + 1))
                crop = tile[:, y0 : y0 + 128, x0 : x0 + 128]
                is_studio[i] = True

            k = int(rng.integers(4))
            fl = bool(rng.integers(2))
            if k:
                crop = np.rot90(crop, k, axes=(1, 2))
            if fl:
                crop = crop[:, :, ::-1]
            raw[i] = crop

        t = torch.from_numpy(raw).to(self.device, dtype=torch.float32)
        return t, torch.from_numpy(is_studio).to(self.device)


def augment_ssl_view(raw, rng, depth_jitter=4):
    """Apply independent depth shift (+-depth_jitter), contrast/gamma jitter, and mild noise."""
    b = raw.shape[0]
    dev = raw.device
    out = raw.clone()
    if depth_jitter > 0:
        shifts = rng.integers(-depth_jitter, depth_jitter + 1, size=b)
        zb = torch.arange(16, device=dev)
        for i, sh in enumerate(shifts):
            if sh != 0:
                out[i] = out[i, (zb + int(sh)).clamp(0, 15)]
    gain = torch.as_tensor(rng.uniform(0.80, 1.20, size=(b, 1, 1, 1)), device=dev, dtype=torch.float32)
    bias = torch.as_tensor(rng.uniform(-16.0, 16.0, size=(b, 1, 1, 1)), device=dev, dtype=torch.float32)
    gamma = torch.as_tensor(rng.uniform(0.85, 1.15, size=(b, 1, 1, 1)), device=dev, dtype=torch.float32)
    out = (out / 255.0).clamp(1e-4, 1.0).pow(gamma) * 255.0
    out = (out * gain + bias + torch.randn_like(out) * 2.5).clamp(0.0, 255.0)
    return out


def compute_transductive_ssl_loss(enc, dec, sim_head, z_head, raw, is_studio, rng, depth_jitter=4):
    """Combined 3D masked high-pass recon + SimSiam depth/contrast invariance + studio z-polarity."""
    b = raw.shape[0]
    dev = raw.device
    z_flip = (torch.rand(b, device=dev) < 0.5) & is_studio
    raw_base = torch.where(z_flip.view(-1, 1, 1, 1), raw.flip(1), raw) if z_flip.any() else raw

    v1_raw = augment_ssl_view(raw_base, rng, depth_jitter=depth_jitter)
    v2_raw = augment_ssl_view(raw_base, rng, depth_jitter=depth_jitter)
    x1 = torch.nan_to_num(prepare_mad_dz_16(v1_raw), nan=0.0, posinf=0.0, neginf=0.0)
    x2 = torch.nan_to_num(prepare_mad_dz_16(v2_raw), nan=0.0, posinf=0.0, neginf=0.0)

    # View 1: masked central high-pass + dz reconstruction
    ch0_c = x1[:, 0, 4:12]
    hp_c = ch0_c - F.avg_pool2d(ch0_c, kernel_size=9, stride=1, padding=4)
    dz_c = x1[:, 1, 4:12]
    tgt = torch.cat((hp_c, dz_c), dim=1).float()
    m1_3d = make_central_surface_mask_128(b, dev, ratio=0.45)
    m2_3d = make_central_surface_mask_128(b, dev, ratio=0.25)
    m_2d = m1_3d[:, 0, 4:5].float()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        s0, s1, s2, u3_1 = enc(x1 * (1.0 - m1_3d))
        pred = dec(s0, s1, s2, u3_1)
        z_out = z_head(u3_1.mean(dim=(-2, -1)))[:, 0]
        _, _, _, u3_2 = enc(x2 * (1.0 - m2_3d))

    # fp32 losses for strict numerical stability
    diff = F.smooth_l1_loss(pred.float(), tgt, beta=0.35, reduction="none")
    l_rec = (diff * m_2d).sum() / (m_2d.sum() * 16.0).clamp_min(1.0)

    p1, z1 = sim_head(u3_1)
    p2, z2 = sim_head(u3_2)
    l_inv = 0.5 * (
        1.0 - F.cosine_similarity(p1, z2, dim=-1).mean()
        + 1.0 - F.cosine_similarity(p2, z1, dim=-1).mean()
    )

    if is_studio.any():
        l_z = F.binary_cross_entropy_with_logits(z_out.float()[is_studio], z_flip[is_studio].float())
    else:
        l_z = l_rec * 0.0

    loss = l_rec + 0.25 * l_inv + 0.10 * l_z
    return loss, l_rec.detach(), l_inv.detach(), l_z.detach()


def sample_donor_batch_128(train_items, batch_size, rng, device, augment=True, bare_frac=0.25, depth_jitter=4):
    """Sample 128x128x16 crops from donor tiles (PHerc0814 + PHerc0009B ONLY) with +-depth_jitter planes."""
    by_sc_mix, by_sc_bare = {}, {}
    for idx, it in enumerate(train_items):
        (by_sc_bare if it["is_bare"] else by_sc_mix).setdefault(it["scroll"], []).append(idx)
    scrolls = sorted(by_sc_mix)

    raw192 = np.empty((batch_size, 16, 192, 192), dtype=np.uint8)
    lab192 = np.empty((batch_size, 1, 192, 192), dtype=np.float32)
    for i in range(batch_size):
        sc = scrolls[i % len(scrolls)]
        use_bare = augment and (rng.random() < bare_frac) and (sc in by_sc_bare) and len(by_sc_bare[sc]) > 0
        pool = by_sc_bare[sc] if use_bare else by_sc_mix[sc]
        it = train_items[pool[int(rng.integers(len(pool)))]]
        if "anchors128" not in it:
            has_sup = (it["mask"] > 0).reshape(32, 16, 32, 16).any((1, 3))
            ys, xs = np.nonzero(has_sup[6:26, 6:26])
            it["anchors128"] = np.stack(((ys + 6) * 16 + 8, (xs + 6) * 16 + 8), axis=-1) if len(ys) else np.array([[256, 256]])
        anc = it["anchors128"]
        cy, cx = anc[int(rng.integers(len(anc)))]
        cy = int(np.clip(cy + (rng.integers(-24, 25) if augment else 0), 96, 512 - 96))
        cx = int(np.clip(cx + (rng.integers(-24, 25) if augment else 0), 96, 512 - 96))
        raw192[i] = it["ct"][:, cy - 96 : cy + 96, cx - 96 : cx + 96]
        lab192[i, 0] = it["mask"][cy - 96 : cy + 96, cx - 96 : cx + 96]

    ct_t = torch.from_numpy(raw192).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab192).to(device, dtype=torch.float32)

    if augment:
        angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=batch_size), device=device, dtype=torch.float32)
        fh = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
        fv = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
        sc_jit = torch.as_tensor(rng.uniform(0.88, 1.12, size=batch_size), device=device, dtype=torch.float32)
    else:
        angles = torch.zeros(batch_size, device=device)
        fh = torch.zeros(batch_size, device=device, dtype=torch.bool)
        fv = torch.zeros(batch_size, device=device, dtype=torch.bool)
        sc_jit = torch.ones(batch_size, device=device)

    scale = (128.0 / 192.0) * sc_jit
    c, s = torch.cos(angles) * scale, torch.sin(angles) * scale
    sx, sy = torch.where(fh, -1.0, 1.0), torch.where(fv, -1.0, 1.0)
    theta = torch.zeros(batch_size, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1] = c * sx, -s * sy
    theta[:, 1, 0], theta[:, 1, 1] = s * sx, c * sy
    grid = F.affine_grid(theta, (batch_size, 1, 128, 128), align_corners=False)

    ct128 = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    lb128 = F.grid_sample(lb_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()

    if augment:
        if depth_jitter > 0:
            shifts = rng.integers(-depth_jitter, depth_jitter + 1, size=batch_size)
            zb = torch.arange(16, device=device)
            for i, sh in enumerate(shifts):
                if sh != 0:
                    ct128[i] = ct128[i, (zb + int(sh)).clamp(0, 15)]
        for i in range(batch_size):
            if rng.random() < 0.15:
                zi = int(rng.integers(1, 15))
                ct128[i, zi] = 0.5 * (ct128[i, zi - 1] + ct128[i, zi + 1])
        gain = torch.as_tensor(rng.uniform(0.78, 1.22, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        bias = torch.as_tensor(rng.uniform(-18.0, 18.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        gamma = torch.as_tensor(rng.uniform(0.85, 1.15, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
        ct128 = (ct128 / 255.0).clamp(1e-4, 1.0).pow(gamma) * 255.0
        ct128 = (ct128 * gain + bias + torch.randn_like(ct128) * 3.0).clamp(0.0, 255.0)

    return prepare_mad_dz_16(ct128), lb128


def run_transductive_ssl(out_dir, steps=6000, batch_size=32, micro_batch=32, lr=3e-4, depth_jitter=4, seed=0, device="cuda"):
    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / f"trans_ssl10_enc_s{seed}_{steps}.pt"
    if final_ckpt.exists():
        print(f"Reusing existing transductive SSL checkpoint: {final_ckpt}", flush=True)
        return final_ckpt

    bank = TransductiveSSLBank128(max_studio_per_scroll=1000, target_frac=0.50, device=device)
    _init_seed(seed)
    rng = np.random.default_rng(seed + 19000)
    ch = (24, 48, 96, 192)
    enc = ResUNetHybridEncoder(ch=ch, bot_w=320, use_attn=True).to(device)
    dec = ResUNetHybridDecoder(ch=ch, bot_w=320, out_ch=16).to(device)
    sim_head = SimSiamHead(dim=320, hid=320, out_dim=256).to(device)
    z_head = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, 1)).to(device)

    params = list(enc.parameters()) + list(dec.parameters()) + list(sim_head.parameters()) + list(z_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.10, final_div_factor=20.0)
    accum = max(1, batch_size // micro_batch)
    assert batch_size == micro_batch * accum

    print(
        f"\n=== 10-Scroll Transductive SSL (seed={seed}, steps={steps}, batch={batch_size} "
        f"[micro={micro_batch}x{accum}], lr={lr}, dj=+-{depth_jitter}) ===",
        flush=True,
    )
    t0 = time.monotonic()
    t_data_acc = 0.0
    t_gpu_acc = 0.0
    n_log = 0
    n_skip = 0
    logs = []
    enc.train(); dec.train(); sim_head.train(); z_head.train()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rec_v = inv_v = z_v = 0.0
        bad = False
        for _ in range(accum):
            td0 = time.monotonic()
            raw, is_st = bank.sample_batch(micro_batch, rng, depth_jitter=depth_jitter)
            t_data_acc += time.monotonic() - td0

            tg0 = time.monotonic()
            loss, l_rec, l_inv, l_z = compute_transductive_ssl_loss(
                enc, dec, sim_head, z_head, raw, is_st, rng, depth_jitter=depth_jitter
            )
            if not torch.isfinite(loss):
                bad = True
                break
            (loss / accum).backward()
            torch.cuda.synchronize()
            t_gpu_acc += time.monotonic() - tg0
            rec_v += float(l_rec) / accum
            inv_v += float(l_inv) / accum
            z_v += float(l_z) / accum

        n_log += 1
        if bad:
            n_skip += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue

        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(gn):
            n_skip += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.step()
        sched.step()

        if step % 250 == 0 or step == steps:
            dt = time.monotonic() - t0
            data_ms = 1000.0 * t_data_acc / max(1, n_log)
            gpu_ms = 1000.0 * t_gpu_acc / max(1, n_log)
            cps = batch_size / max(1e-6, (data_ms + gpu_ms) / 1000.0)
            eta_m = ((steps - step) * (dt / step)) / 60.0
            vram = torch.cuda.max_memory_allocated() / 1e6
            print(
                f"  [TransSSL s{seed}] step={step:5d}/{steps} rec={rec_v:.4f} inv={inv_v:.4f} zpol={z_v:.4f} "
                f"skip={n_skip} | data={data_ms:.0f}ms gpu={gpu_ms:.0f}ms ({cps:.0f} crops/s, VRAM={vram:.0f}MB) ETA={eta_m:.1f}m",
                flush=True,
            )
            logs.append({"step": step, "rec": rec_v, "inv": inv_v, "zpol": z_v, "data_ms": data_ms, "gpu_ms": gpu_ms, "crops_s": cps})
            t_data_acc = 0.0; t_gpu_acc = 0.0; n_log = 0

        if step in (3000, steps):
            ck = out_dir / f"trans_ssl10_enc_s{seed}_{step}.pt"
            torch.save(
                {
                    "enc": enc.state_dict(),
                    "dec": dec.state_dict(),
                    "sim_head": sim_head.state_dict(),
                    "z_head": z_head.state_dict(),
                    "step": step,
                    "seed": seed,
                    "depth_jitter": depth_jitter,
                },
                ck,
            )
            print(f"  Saved transductive SSL checkpoint: {ck}", flush=True)

    _write_json(out_dir / f"trans_ssl10_log_s{seed}_{steps}.json", {"steps": steps, "elapsed_s": time.monotonic() - t0, "logs": logs})
    return final_ckpt


def train_sft_arm(
    arm_name,
    out_dir,
    donor_tr,
    donor_va,
    steps=8000,
    batch_size=32,
    micro_batch=32,
    lr=4e-4,
    enc_lr_mult=0.4,
    depth_jitter=4,
    enc_ckpt=None,
    ssl_anchor_w=0.0,
    ssl_bank=None,
    seed=0,
    compile_model=False,
    device="cuda",
):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{arm_name}_s{seed}_ema.pt"
    if ckpt_path.exists():
        print(f"Reusing existing SFT EMA checkpoint: {ckpt_path}", flush=True)
        model = ResUNetHybridSeg(ch=(24, 48, 96, 192), bot_w=320, use_attn=True).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        return model

    _init_seed(seed + 100)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(seed + 22000)
    model = ResUNetHybridSeg(ch=(24, 48, 96, 192), bot_w=320, use_attn=True).to(device)

    dec_ssl = sim_head = z_head = None
    if enc_ckpt is not None:
        sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
        enc_sd = sd["enc"] if isinstance(sd, dict) and "enc" in sd else sd
        model.encoder.load_state_dict(enc_sd, strict=True)
        print(f"  Loaded pretrained encoder from {enc_ckpt}", flush=True)
        if ssl_anchor_w > 0.0:
            dec_ssl = ResUNetHybridDecoder(ch=(24, 48, 96, 192), bot_w=320, out_ch=16).to(device)
            sim_head = SimSiamHead(dim=320, hid=320, out_dim=256).to(device)
            z_head = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, 1)).to(device)
            if isinstance(sd, dict) and "dec" in sd:
                dec_ssl.load_state_dict(sd["dec"])
                sim_head.load_state_dict(sd["sim_head"])
                z_head.load_state_dict(sd["z_head"])

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    if enc_ckpt is not None:
        pg = [
            {"params": list(model.encoder.parameters()), "lr": lr * enc_lr_mult},
            {"params": list(model.decoder.parameters()), "lr": lr},
        ]
        max_lrs = [lr * enc_lr_mult, lr]
    else:
        pg = [{"params": list(model.parameters()), "lr": lr}]
        max_lrs = [lr]

    if ssl_anchor_w > 0.0:
        ssl_aux_params = list(dec_ssl.parameters()) + list(sim_head.parameters()) + list(z_head.parameters())
        pg.append({"params": ssl_aux_params, "lr": lr * 0.5})
        max_lrs.append(lr * 0.5)

    opt = torch.optim.AdamW(pg, weight_decay=0.02, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=steps, pct_start=0.10, final_div_factor=30.0)
    model_fwd = torch.compile(model) if (compile_model and ssl_anchor_w == 0.0) else model
    accum = max(1, batch_size // micro_batch)
    assert batch_size == micro_batch * accum

    print(
        f"\n=== SFT [{arm_name} | seed={seed} | steps={steps} | batch={batch_size} ({micro_batch}x{accum}) "
        f"| dj=+-{depth_jitter} | enc_ckpt={enc_ckpt is not None} | ssl_anchor={ssl_anchor_w} | compile={compile_model}] ===",
        flush=True,
    )
    t0 = time.monotonic()
    t_data_acc = t_gpu_acc = 0.0
    n_log = 0
    logs = []
    all_params = [p for g in pg for p in g["params"]]

    for step in range(1, steps + 1):
        model.train()
        if ssl_anchor_w > 0.0:
            dec_ssl.train(); sim_head.train(); z_head.train()
        opt.zero_grad(set_to_none=True)
        sup_v = ssl_v = 0.0
        for _ in range(accum):
            td0 = time.monotonic()
            xb, yb = sample_donor_batch_128(donor_tr, micro_batch, rng, device, augment=True, bare_frac=0.25, depth_jitter=depth_jitter)
            raw_ssl, is_st = (ssl_bank.sample_batch(micro_batch, rng, depth_jitter=depth_jitter) if (ssl_anchor_w > 0.0 and ssl_bank is not None) else (None, None))
            t_data_acc += time.monotonic() - td0

            tg0 = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model_fwd(xb)
            l_sup = central96_hardneg_bce_dice(lg.float(), yb)
            loss = l_sup
            if ssl_anchor_w > 0.0 and raw_ssl is not None:
                l_ssl, _, _, _ = compute_transductive_ssl_loss(
                    model.encoder, dec_ssl, sim_head, z_head, raw_ssl, is_st, rng, depth_jitter=depth_jitter
                )
                loss = loss + ssl_anchor_w * l_ssl
                ssl_v += float(l_ssl.detach()) / accum
            (loss / accum).backward()
            torch.cuda.synchronize()
            t_gpu_acc += time.monotonic() - tg0
            sup_v += float(l_sup.detach()) / accum

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        n_log += 1

        # EMA update (0.996 decay after warmup)
        dec_ema = 0.996 if step > 400 else 0.98
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(dec_ema).add_(pm, alpha=1.0 - dec_ema)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        if step % 500 == 0 or step == steps:
            ema.eval()
            vrng = np.random.default_rng(999)
            vls = []
            with torch.inference_mode():
                for _ in range(8):
                    xv, yv = sample_donor_batch_128(donor_va, min(16, micro_batch), vrng, device, augment=False, bare_frac=0.0, depth_jitter=0)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vls.append(float(central96_hardneg_bce_dice(ema(xv).float(), yv)))
            val_l = float(np.mean(vls))
            dt = time.monotonic() - t0
            data_ms = 1000.0 * t_data_acc / max(1, n_log)
            gpu_ms = 1000.0 * t_gpu_acc / max(1, n_log)
            cps = batch_size / max(1e-6, (data_ms + gpu_ms) / 1000.0)
            eta_m = ((steps - step) * (dt / step)) / 60.0
            vram = torch.cuda.max_memory_allocated() / 1e6
            print(
                f"  [{arm_name:20s} s{seed}] step={step:5d}/{steps} sup={sup_v:.3f} ssl={ssl_v:.3f} ema_val={val_l:.3f} "
                f"| data={data_ms:.0f}ms gpu={gpu_ms:.0f}ms ({cps:.0f} crops/s, VRAM={vram:.0f}MB) ETA={eta_m:.1f}m",
                flush=True,
            )
            logs.append({"step": step, "sup": sup_v, "ssl": ssl_v, "ema_val": val_l, "data_ms": data_ms, "gpu_ms": gpu_ms, "crops_s": cps})
            t_data_acc = t_gpu_acc = 0.0; n_log = 0

        if step == 5000 and steps > 5000:
            ck5 = out_dir / f"{arm_name}_s{seed}_step5000_ema.pt"
            torch.save(ema.state_dict(), ck5)

    torch.save(ema.state_dict(), ckpt_path)
    _write_json(out_dir / f"{arm_name}_s{seed}_log.json", {"arm": arm_name, "seed": seed, "steps": steps, "elapsed_s": time.monotonic() - t0, "logs": logs})
    return ema


@torch.inference_mode()
def evaluate_ckpt_locked(ckpt_path, tag, out_dir, ref_tag="scratch_eq_s0", device="cuda"):
    """Score checkpoint on exact locked pixels (0841 + w058 + w060) with paired block-bootstrap 95% CIs."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from bootstrap_ci import bootstrap_ap_ci_2d, paired_bootstrap_delta_2d, paired_bootstrap_delta_841
    from h1_surface_ssl_gate import infer_seamless_mad_128
    from locked_eval import load_pherc1447_locked, load_stored_1447_map
    from repro_seamless_eval import seam_ratio
    from wide_dense_adapt import load_supervised_studio_tiles

    model = ResUNetHybridSeg(ch=(24, 48, 96, 192), bot_w=320, use_attn=True).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_locked("w058"), load_pherc1447_locked("w060")]

    map_fp = out_dir / f"maps_{tag}.npz"
    if map_fp.exists():
        z = np.load(map_fp)
        p841_f, p841_r = z["p841_f"], z["p841_r"]
        w58_f, w58_r = z["w058_f"], z["w058_r"]
        w60_f, w60_r = z["w060_f"], z["w060_r"]
    else:
        p841_f, p841_r = [], []
        for idx_t, it in enumerate(eval_841, 1):
            p841_f.append(infer_seamless_mad_128(model, it["ct"], stride=32, batch_size=32, tta=4, device=device))
            p841_r.append(infer_seamless_mad_128(model, it["ct"][::-1].copy(), stride=32, batch_size=32, tta=1, device=device))
            if idx_t % 16 == 0 or idx_t == len(eval_841):
                print(f"  [eval {tag}] PHerc0841 tiles {idx_t}/{len(eval_841)} done", flush=True)
        p841_f, p841_r = np.stack(p841_f), np.stack(p841_r)
        w58_f = infer_seamless_mad_128(model, eval_1447[0]["ct"], stride=32, batch_size=32, tta=4, device=device)
        w58_r = infer_seamless_mad_128(model, eval_1447[0]["ct"][::-1].copy(), stride=32, batch_size=32, tta=1, device=device)
        print(f"  [eval {tag}] PHerc1447_w058 done", flush=True)
        w60_f = infer_seamless_mad_128(model, eval_1447[1]["ct"], stride=32, batch_size=32, tta=4, device=device)
        w60_r = infer_seamless_mad_128(model, eval_1447[1]["ct"][::-1].copy(), stride=32, batch_size=32, tta=1, device=device)
        print(f"  [eval {tag}] PHerc1447_w060 done", flush=True)
        np.savez_compressed(
            map_fp,
            p841_f=p841_f.astype(np.float16), p841_r=p841_r.astype(np.float16),
            w058_f=w58_f.astype(np.float16), w058_r=w58_r.astype(np.float16),
            w060_f=w60_f.astype(np.float16), w060_r=w60_r.astype(np.float16),
        )

    def _to_prob(arr):
        a = arr.astype(np.float32)
        if np.nanmin(a) < -1e-3 or np.nanmax(a) > 1.0 + 1e-3:
            return 1.0 / (1.0 + np.exp(-np.clip(a, -15.0, 15.0)))
        return a

    p841_fp, p841_rp = _to_prob(p841_f), _to_prob(p841_r)
    w58_fp, w58_rp = _to_prob(w58_f), _to_prob(w58_r)
    w60_fp, w60_rp = _to_prob(w60_f), _to_prob(w60_r)

    # Exact metrics
    pf, pr, yt = [], [], []
    for i, it in enumerate(eval_841):
        m = it["mask"] > 0
        pf.append(p841_fp[i][m]); pr.append(p841_rp[i][m]); yt.append(it["mask"][m] == 2)
    pf, pr, yt = np.concatenate(pf), np.concatenate(pr), np.concatenate(yt)
    res = {
        "tag": tag,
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
            "seam_ratio": float(seam_ratio(mf)),
            "bare_mean_prob": float(mf[m & (~w["ink"])].mean()),
            "ci95": ci["ci95"],
        }
    res["macro_ap"] = float(np.mean([res["PHerc0841"]["ap"], res["PHerc1447_w058"]["ap"], res["PHerc1447_w060"]["ap"]]))
    res["macro_auc"] = float(np.mean([res["PHerc0841"]["auc"], res["PHerc1447_w058"]["auc"], res["PHerc1447_w060"]["auc"]]))

    # Paired bootstrap vs scratch_eq_s0 (if available)
    ref_fp = ROOT / "outputs/foundation/h1_surface_ssl_gate/maps_scratch_eq_s0.npz"
    if ref_fp.exists():
        rz = np.load(ref_fp)
        res["paired_vs_scratch_eq_s0"] = {
            "PHerc0841": paired_bootstrap_delta_841(p841_fp, _to_prob(rz["p841_fwd"]), eval_841),
            "PHerc1447_w058": paired_bootstrap_delta_2d(w58_fp, _to_prob(rz["w058_fwd"]), eval_1447[0]["ink"], eval_1447[0]["mask"]),
            "PHerc1447_w060": paired_bootstrap_delta_2d(w60_fp, _to_prob(rz["w060_fwd"]), eval_1447[1]["ink"], eval_1447[1]["mask"]),
        }

    # Ensemble complementarity vs argus256tta (80/20 blend, with paired CI!)
    ens_arg = {}
    for w, mf in ((eval_1447[0], w58_fp), (eval_1447[1], w60_fp)):
        arg = load_stored_1447_map(w, "argus256tta")
        if arg is not None:
            blend = 0.8 * arg + 0.2 * mf
            ens_arg[w["name"]] = paired_bootstrap_delta_2d(blend, arg, w["ink"], w["mask"])
    res["ensemble_80_20_vs_argus256tta"] = ens_arg

    _write_json(out_dir / f"eval_{tag}.json", res)
    r8, r58, r60 = res["PHerc0841"], res["PHerc1447_w058"], res["PHerc1447_w060"]
    print(
        f"  EVAL [{tag:24s}] 841={r8['ap']:.3f}/{r8['auc']:.3f}(r={r8['rev_auc']:.2f}) | "
        f"w058={r58['ap']:.3f}/{r58['auc']:.3f}(r={r58['rev_auc']:.2f}, bare={r58['bare_mean_prob']:.2f}) | "
        f"w060={r60['ap']:.3f}/{r60['auc']:.3f}(r={r60['rev_auc']:.2f}) | Macro={res['macro_ap']:.4f}/{res['macro_auc']:.4f}",
        flush=True,
    )
    if "paired_vs_scratch_eq_s0" in res:
        pv = res["paired_vs_scratch_eq_s0"]
        print(
            f"    vs scratch_eq_s0: 841={pv['PHerc0841']['delta']:+.4f} {pv['PHerc0841']['ci95']} | "
            f"w058={pv['PHerc1447_w058']['delta']:+.4f} {pv['PHerc1447_w058']['ci95']} | "
            f"w060={pv['PHerc1447_w060']['delta']:+.4f} {pv['PHerc1447_w060']['ci95']}",
            flush=True,
        )
    if ens_arg:
        print(
            f"    0.8*argus256tta+0.2*model: w058={ens_arg['PHerc1447_w058']['delta']:+.4f} {ens_arg['PHerc1447_w058']['ci95']} | "
            f"w060={ens_arg['PHerc1447_w060']['delta']:+.4f} {ens_arg['PHerc1447_w060']['ci95']}",
            flush=True,
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ssl", "scratch", "sft", "joint_sft", "eval", "full_trans"])
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--ssl-steps", type=int, default=6000)
    ap.add_argument("--sft-steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--ssl-lr", type=float, default=3e-4)
    ap.add_argument("--enc-lr-mult", type=float, default=0.4)
    ap.add_argument("--ssl-anchor-w", type=float, default=0.15)
    ap.add_argument("--depth-jitter", type=int, default=4)
    ap.add_argument("--enc-ckpt", default=None)
    ap.add_argument("--eval-ckpt", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile (Inductor Triton fusion, ~1.5x speedup)")
    ap.add_argument("--donor-pack", default=None, help="Optional pre-packed .npz donor bank for remote GPU (mcr.local)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    def load_donors():
        if args.donor_pack:
            dp = Path(args.donor_pack)
            cts = np.load(dp / "cts.npy", mmap_mode="r")
            msks = np.load(dp / "masks.npy", mmap_mode="r")
            meta = json.loads((dp / "meta.json").read_text())
            items = [{"ct": cts[i], "mask": msks[i], "scroll": m["scroll"], "is_bare": bool(m["is_bare"])} for i, m in enumerate(meta)]
            print(f"Loaded mmap donor pack {dp}: {len(items)} tiles", flush=True)
        else:
            from resunet_384_wholeletter import load_all_donor_tiles_with_bare
            items = load_all_donor_tiles_with_bare(TRAIN_SCROLLS)
        # Deterministic 90/10 split identical across GB10 and mcr.local
        rng_sp = np.random.default_rng(42)
        idx = np.arange(len(items))
        rng_sp.shuffle(idx)
        nv = max(1, int(round(len(items) * 0.10)))
        va = [items[i] for i in idx[:nv]]
        tr = [items[i] for i in idx[nv:]]
        return tr, va

    if args.mode == "ssl":
        run_transductive_ssl(
            out_dir, steps=args.ssl_steps, batch_size=args.batch, micro_batch=args.micro_batch,
            lr=args.ssl_lr, depth_jitter=args.depth_jitter, seed=args.seed, device=device,
        )
    elif args.mode == "scratch":
        tr, va = load_donors()
        train_sft_arm(
            "scratch_dj4", out_dir, tr, va, steps=args.sft_steps, batch_size=args.batch,
            micro_batch=args.micro_batch, lr=args.lr, depth_jitter=args.depth_jitter,
            enc_ckpt=None, ssl_anchor_w=0.0, seed=args.seed, compile_model=args.compile, device=device,
        )
        if not args.donor_pack:
            evaluate_ckpt_locked(out_dir / f"scratch_dj4_s{args.seed}_ema.pt", f"scratch_dj4_s{args.seed}", out_dir, device=device)
    elif args.mode == "sft":
        assert args.enc_ckpt, "--enc-ckpt required for --mode sft"
        tr, va = load_donors()
        arm = args.tag or "trans_ssl_then_sft"
        train_sft_arm(
            arm, out_dir, tr, va, steps=args.sft_steps, batch_size=args.batch,
            micro_batch=args.micro_batch, lr=args.lr, enc_lr_mult=args.enc_lr_mult,
            depth_jitter=args.depth_jitter, enc_ckpt=args.enc_ckpt, ssl_anchor_w=0.0, seed=args.seed, compile_model=args.compile, device=device,
        )
        if not args.donor_pack:
            evaluate_ckpt_locked(out_dir / f"{arm}_s{args.seed}_ema.pt", f"{arm}_s{args.seed}", out_dir, device=device)
    elif args.mode == "joint_sft":
        assert args.enc_ckpt, "--enc-ckpt required for --mode joint_sft"
        tr, va = load_donors()
        bank = TransductiveSSLBank128(max_studio_per_scroll=1000, target_frac=0.50, device=device)
        arm = args.tag or "trans_ssl_joint_sft"
        train_sft_arm(
            arm, out_dir, tr, va, steps=args.sft_steps, batch_size=args.batch,
            micro_batch=args.micro_batch, lr=args.lr, enc_lr_mult=args.enc_lr_mult,
            depth_jitter=args.depth_jitter, enc_ckpt=args.enc_ckpt, ssl_anchor_w=args.ssl_anchor_w,
            ssl_bank=bank, seed=args.seed, device=device,
        )
        if not args.donor_pack:
            evaluate_ckpt_locked(out_dir / f"{arm}_s{args.seed}_ema.pt", f"{arm}_s{args.seed}", out_dir, device=device)
    elif args.mode == "full_trans":
        enc_ck = run_transductive_ssl(
            out_dir, steps=args.ssl_steps, batch_size=args.batch, micro_batch=args.micro_batch,
            lr=args.ssl_lr, depth_jitter=args.depth_jitter, seed=args.seed, device=device,
        )
        tr, va = load_donors()
        bank = TransductiveSSLBank128(max_studio_per_scroll=1000, target_frac=0.50, device=device)
        train_sft_arm(
            "trans_ssl_joint_sft", out_dir, tr, va, steps=args.sft_steps, batch_size=args.batch,
            micro_batch=args.micro_batch, lr=args.lr, enc_lr_mult=args.enc_lr_mult,
            depth_jitter=args.depth_jitter, enc_ckpt=str(enc_ck), ssl_anchor_w=args.ssl_anchor_w,
            ssl_bank=bank, seed=args.seed, device=device,
        )
        evaluate_ckpt_locked(out_dir / f"trans_ssl_joint_sft_s{args.seed}_ema.pt", f"trans_ssl_joint_sft_s{args.seed}", out_dir, device=device)
    elif args.mode == "eval":
        assert args.eval_ckpt and args.tag
        evaluate_ckpt_locked(args.eval_ckpt, args.tag, out_dir, device=device)


if __name__ == "__main__":
    main()
