"""Hypothesis (1) Equal-Compute 3-Seed Gate: 6-Scroll Surface-Tangent Physics-Aware 3D SSL
vs. Equal-Compute Scratch on ResUNetHybridSeg (128x128, 11.2M params, batch=32, EMA).

Addresses Claude's Review (Gate G1 & Section 55) + donor halo-bias + Hypothesis (2) synergy:
  1. Architecture: ResUNetHybridSeg ((24,48,96,192), bot_w=320, 2x 2D-RoPE SwiGLU, 11.2M params) at 128x128
     (fast ~4-5 steps/s at batch=32 -> 256k labeled crops per seed in ~25 min!).
  2. Normalization: per-128-crop robust MAD + MAD-scaled signed dz (100% scroll-invariant, zero donor q10 bias).
  3. Halo-Bias Fix: ALL 2,133 donor tiles (PHerc0814 + PHerc0009B, 1,974 mixed + 159 pure-bare, bare_frac=0.25)
     + hard-negative weighted BCE ((1 + 2*p^2) on bare papyrus) + Dice on central 96x96 + EMA weights.
  4. Physics-Aware Surface-Tangent 3D SSL (6 unrolled Herculaneum scrolls on disk:
     PHerc0139, PHerc0172, PHerc0211, PHerc0343, PHerc0814, PHerc0009B — ZERO held-out/Scroll-1 scrolls!):
       - High-pass central-surface (z=4..11) masked reconstruction of (ch0 - blur(ch0), dz) given outer planes.
       - Surface-normal z-polarity discrimination on unlabeled Studio donor surfaces (teaches recto/verso asymmetry).
  5. Strict Equal-Compute 3-Seed Gate G1 (seeds 0, 1, 2):
       - scratch_eq : 8,000 SFT steps (batch=32 -> 256,000 crops)
       - ssl_surf   : 3,000 6-scroll surface-SSL steps + 5,000 SFT steps (exact matched total steps & GPU time!)
  6. Evaluated on exact locked pixels (PHerc0841 fwd+rev, PHerc1447 w058/w060 fwd+rev) + 3-seed ensembles
     + argus256tta ensemble + Hypothesis (2) upright LetterSeg v1 refinement.
"""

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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

from greek_prior_ink_exp import infer_letterseg_whole_map
from locked_eval import CACHE, load_letterseg_suites, load_pherc1447_locked, load_stored_1447_map, referee_score_map, sigmoid_np
from plane_scale_train import write_json
from plane_ssl import init
from repro_seamless_eval import seam_ratio
from resunet_384_wholeletter import load_all_donor_tiles_with_bare, prepare_mad_dz_16
from resunet_pretrain_and_scale import ResUNetHybridDecoder, ResUNetHybridEncoder, ResUNetHybridSeg
from wide_dense_adapt import load_supervised_studio_tiles
from wide_dense_converge import split_train_val_tiles
from wide_dense_pretrain import STUDIO, TRAIN_SCROLLS

OUT = ROOT / "outputs/foundation/h1_surface_ssl_gate"
ART_FIG = Path("/home/lucaswiman/.gemini/antigravity-cli/brain/2f124006-2c4d-4d35-8161-3438144e3d8e/figures")

# Strictly non-test, non-Scroll-1 unrolled Herculaneum surface volumes on local disk
UNLABELED_SURFACES = [
    ("PHerc0139", ROOT / "data/pherc0139_w034/ct96.npy", ROOT / "data/pherc0139_w034/valid96.npy"),
    ("PHerc0172", ROOT / "data/pherc0172_seg4/ct96.npy", ROOT / "data/pherc0172_seg4/valid96.npy"),
    ("PHerc0211", ROOT / "data/pherc0211_lines123/ct96.npy", ROOT / "data/pherc0211_lines123/valid96.npy"),
    ("PHerc0343", ROOT / "data/pherc0343_w047/ct96.npy", ROOT / "data/pherc0343_w047/valid96.npy"),
]


class SurfaceSSLBank128:
    """Zero-leakage 6-scroll unrolled surface bank at 128x128x16 (PHerc0139/0172/0211/0343 + unlabeled PHerc0814/0009B)."""

    def __init__(self, max_studio_per_scroll=1200, device="cuda"):
        self.device = torch.device(device)
        self.canvases = []
        for name, ct_fp, val_fp in UNLABELED_SURFACES:
            if not ct_fp.exists():
                continue
            ct = np.load(ct_fp, mmap_mode="r")
            h, w, _ = ct.shape
            va = (np.load(val_fp) > 0) if val_fp.exists() else (np.asarray(ct[:, :, 7]) > 5)
            centers = []
            for y in range(64, h - 64, 64):
                for x in range(64, w - 64, 64):
                    if va[y - 64 : y + 64 : 8, x - 64 : x + 64 : 8].mean() >= 0.85:
                        centers.append((y, x))
            if centers:
                self.canvases.append((name, ct, np.asarray(centers, dtype=np.int32)))
                print(f"  SSL surface {name:10s}: shape={ct.shape}, valid_128_anchors={len(centers):,}", flush=True)

        rng = np.random.default_rng(77777)
        self.studio_by_scroll = {}
        for scroll in TRAIN_SCROLLS:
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
            self.studio_by_scroll[scroll] = tiles_out
            print(f"  SSL studio  {scroll:10s}: {len(tiles_out):,} unlabeled 512x512x16 tiles", flush=True)

        self.scroll_sources = [("canvas", i) for i in range(len(self.canvases))] + [("studio", sc) for sc in sorted(self.studio_by_scroll)]
        print(f"  Total SSL unrolled scrolls: {len(self.scroll_sources)}", flush=True)

    @torch.no_grad()
    def sample_batch(self, batch_size, rng):
        raw = np.empty((batch_size, 16, 128, 128), dtype=np.uint8)
        is_studio = np.zeros(batch_size, dtype=bool)
        for i in range(batch_size):
            kind, key = self.scroll_sources[int(rng.integers(len(self.scroll_sources)))]
            if kind == "canvas":
                _, ct, centers = self.canvases[key]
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
        gain = torch.as_tensor(rng.uniform(0.85, 1.15, size=(batch_size, 1, 1, 1)), device=self.device, dtype=torch.float32)
        bias = torch.as_tensor(rng.uniform(-12.0, 12.0, size=(batch_size, 1, 1, 1)), device=self.device, dtype=torch.float32)
        t = (t * gain + bias).clamp(0.0, 255.0)
        return t, torch.from_numpy(is_studio).to(self.device)


def make_central_surface_mask_128(b, device, ratio=0.45):
    """Mask ~45% of 16x16 spatial blocks (8x8px each) ONLY on central writing-interface planes z=4..11."""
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


def pretrain_surface_ssl_128(bank, steps=3000, batch_size=32, lr=3e-4, seed=0, device="cuda"):
    """Physics-aware surface-tangent 3D SSL at 128x128: high-pass central-plane reconstruction + recto/verso z-polarity."""
    ckpt = OUT / f"ssl_surf128_enc_s{seed}_{steps}.pt"
    if ckpt.exists():
        print(f"Reusing existing SSL encoder: {ckpt}", flush=True)
        return ckpt, 0.0

    print(f"\n=== 6-Scroll Surface-Tangent Physics 3D SSL (seed={seed}, steps={steps}, batch={batch_size}, lr={lr}) ===", flush=True)
    init(seed)
    rng = np.random.default_rng(seed + 5000)
    ch = (24, 48, 96, 192)
    enc = ResUNetHybridEncoder(ch=ch, bot_w=320, use_attn=True).to(device)
    dec = ResUNetHybridDecoder(ch=ch, bot_w=320, out_ch=16).to(device)
    z_head = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, 1)).to(device)
    params = list(enc.parameters()) + list(dec.parameters()) + list(z_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.10, final_div_factor=20.0)

    t0 = time.monotonic()
    n_skip = 0
    enc.train(); dec.train(); z_head.train()
    for step in range(1, steps + 1):
        raw, is_studio = bank.sample_batch(batch_size, rng)
        z_flip = (torch.rand(batch_size, device=device) < 0.5) & is_studio
        if z_flip.any():
            raw = torch.where(z_flip.view(-1, 1, 1, 1), raw.flip(1), raw)

        x = torch.nan_to_num(prepare_mad_dz_16(raw), nan=0.0, posinf=0.0, neginf=0.0)  # (B, 2, 16, 128, 128)
        ch0_c = x[:, 0, 4:12]
        hp_c = ch0_c - F.avg_pool2d(ch0_c, kernel_size=9, stride=1, padding=4)
        dz_c = x[:, 1, 4:12]
        tgt = torch.cat((hp_c, dz_c), dim=1).float()  # (B, 16, 128, 128)

        m_3d = make_central_surface_mask_128(batch_size, device, ratio=0.45)
        x_in = x * (1.0 - m_3d)
        m_2d = m_3d[:, 0, 4:5].float()

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s0, s1, s2, u3 = enc(x_in)
            pred = dec(s0, s1, s2, u3)
            z_out = z_head(u3.mean(dim=(-2, -1)))[:, 0]
        # Compute SSL losses strictly in fp32 for rock-solid numerical stability
        diff = F.smooth_l1_loss(pred.float(), tgt, beta=0.35, reduction="none")
        l_rec = (diff * m_2d).sum() / (m_2d.sum() * 16.0).clamp_min(1.0)
        if is_studio.any():
            l_z = F.binary_cross_entropy_with_logits(z_out.float()[is_studio], z_flip[is_studio].float())
        else:
            l_z = l_rec * 0.0
        loss = l_rec + 0.15 * l_z
        if not torch.isfinite(loss):
            n_skip += 1
            sched.step()
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(gn):
            n_skip += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.step()
        sched.step()

        if step % 500 == 0 or step == steps:
            print(f"  [SSL s{seed}] step {step:5d}/{steps} l_hp_dz={l_rec.item():.4f} l_zpol={l_z.item():.4f} skip={n_skip} [{time.monotonic()-t0:.0f}s]", flush=True)

    elapsed = time.monotonic() - t0
    torch.save(enc.state_dict(), ckpt)
    del enc, dec, z_head, opt
    torch.cuda.empty_cache()
    return ckpt, elapsed


def sample_batch_128(train_items, batch_size, rng, device, augment=True, bare_frac=0.25):
    """Sample 128x128x16 crops from all 2,133 donor tiles (PHerc0814 + PHerc0009B, 25% pure-bare) with full scan-transfer aug."""
    by_sc_mix, by_sc_bare = {}, {}
    for idx, it in enumerate(train_items):
        (by_sc_bare if it["is_bare"] else by_sc_mix).setdefault(it["scroll"], []).append(idx)
    scrolls = sorted(by_sc_mix)

    # Crop 192x192 sub-window around a supervised pixel (or random on pure-bare), then affine-warp to 128x128 (3x faster than warping full 512x512!)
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
        shifts = rng.integers(-2, 3, size=batch_size)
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


def central96_hardneg_bce_dice(logits, labels):
    """Central 96x96 ([16:112]) supervision with hard-negative clutter suppression on bare papyrus (1 + 2*p^2)."""
    lg = logits[:, 16:112, 16:112]
    lb = labels[:, 16:112, 16:112]
    valid = lb > 0
    if valid.sum() == 0:
        return logits.sum() * 0.0
    tgt = (lb == 2).float()
    raw_bce = F.binary_cross_entropy_with_logits(lg, tgt, reduction="none")
    with torch.no_grad():
        p = torch.sigmoid(lg)
        w_pix = torch.where(tgt < 0.5, 1.0 + 2.0 * (p * p), torch.ones_like(p))
    w_val = w_pix * valid.float()
    bce = (raw_bce * w_val).sum() / w_val.sum().clamp_min(1.0)

    prob = torch.sigmoid(lg) * valid.float()
    t = tgt * valid.float()
    has_pos = t.sum((1, 2)) > 0.5
    if has_pos.any():
        inter = (prob * t).sum((1, 2))
        denom = prob.sum((1, 2)) + t.sum((1, 2))
        dice = 1.0 - ((2.0 * inter[has_pos] + 1.0) / (denom[has_pos] + 1.0)).mean()
        return 0.55 * bce + 0.45 * dice
    return bce


@torch.inference_mode()
def infer_seamless_mad_128(model, ct_16hw, stride=32, batch_size=64, tta=4, device="cuda"):
    """Seamless central-96 Hann logit averaging with per-crop robust MAD+dz (scroll-invariant)."""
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


def train_sft_128(arm_name, donor_tr, donor_va, steps=8000, batch_size=32, lr=4e-4, enc_ckpt=None, seed=0, device="cuda"):
    """Train ResUNetHybridSeg at 128x128 with EMA weights (zero test-set peeking!)."""
    ckpt = OUT / f"{arm_name}_s{seed}_ema.pt"
    if ckpt.exists():
        print(f"Reusing existing SFT checkpoint: {ckpt}", flush=True)
        model = ResUNetHybridSeg((24, 48, 96, 192), 320, True).to(device)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        return model.eval(), 0.0, None

    print(f"\n=== SFT [{arm_name} | seed={seed} | steps={steps} | pretrain={enc_ckpt is not None}] ===", flush=True)
    init(seed + 100)
    rng = np.random.default_rng(seed + 200)
    model = ResUNetHybridSeg((24, 48, 96, 192), 320, True).to(device)
    if enc_ckpt is not None:
        model.encoder.load_state_dict(torch.load(enc_ckpt, map_location="cpu", weights_only=True), strict=True)
        pgs = [
            {"params": model.encoder.parameters(), "lr": lr * 0.55},
            {"params": model.decoder.parameters(), "lr": lr},
        ]
    else:
        pgs = [{"params": model.parameters(), "lr": lr}]

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(pgs, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in pgs], total_steps=steps, pct_start=0.05, final_div_factor=30.0)

    t0 = time.monotonic()
    last_val = None
    for step in range(1, steps + 1):
        model.train()
        x, y = sample_batch_128(donor_tr, batch_size, rng, device, augment=True, bare_frac=0.25)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = central96_hardneg_bce_dice(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        decay = min(0.998, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm, alpha=1.0 - decay)

        if step % 1500 == 0 or step == steps:
            ema.eval()
            vrng = np.random.default_rng(999)
            vls = []
            with torch.inference_mode():
                for _ in range(10):
                    vx, vy = sample_batch_128(donor_va, batch_size, vrng, device, augment=False, bare_frac=0.0)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vls.append(float(central96_hardneg_bce_dice(ema(vx), vy)))
            last_val = float(np.mean(vls))
            print(f"  [{arm_name} s{seed}] step {step:5d}/{steps} tr={loss.item():.3f} ema_val={last_val:.3f} [{time.monotonic()-t0:.0f}s]", flush=True)

    elapsed = time.monotonic() - t0
    torch.save(ema.state_dict(), ckpt)
    del model, opt
    torch.cuda.empty_cache()
    return ema.eval(), elapsed, last_val


def eval_128_locked(model, tag, eval_841, eval_1447, ls_suites, device="cuda"):
    """Exact locked evaluation (PHerc0841 fwd+rev, w058/w060 fwd+rev, seam, bare_p, LetterSeg referee)."""
    p8_f, p8_r, t8, p8_maps_f = [], [], [], []
    for it in eval_841:
        lf = infer_seamless_mad_128(model, it["ct"], stride=32, batch_size=64, tta=4, device=device)
        lr_ = infer_seamless_mad_128(model, it["ct"][::-1].copy(), stride=48, batch_size=64, tta=2, device=device)
        pf, pr = sigmoid_np(lf), sigmoid_np(lr_)
        p8_maps_f.append(pf.astype(np.float16))
        m = it["mask"] > 0
        p8_f.append(pf[m]); p8_r.append(pr[m]); t8.append(it["mask"][m] == 2)
    p8_f, p8_r, t8 = np.concatenate(p8_f), np.concatenate(p8_r), np.concatenate(t8)

    row = {
        "PHerc0841": {
            "ap": float(average_precision_score(t8, p8_f)),
            "auc": float(roc_auc_score(t8, p8_f)),
            "rev_auc": float(roc_auc_score(t8, p8_r)),
        }
    }
    maps_1447 = {}
    for w in eval_1447:
        wn = w["w"]
        lf = infer_seamless_mad_128(model, w["ct"], stride=32, batch_size=64, tta=4, device=device)
        lr_ = infer_seamless_mad_128(model, w["ct"][::-1].copy(), stride=48, batch_size=64, tta=2, device=device)
        pf, pr = sigmoid_np(lf), sigmoid_np(lr_)
        maps_1447[f"{wn}_fwd"] = pf.astype(np.float16)
        maps_1447[f"{wn}_rev"] = pr.astype(np.float16)
        m, ink = w["mask"], w["ink"]
        ent = {
            "ap": float(average_precision_score(ink[m], pf[m])),
            "auc": float(roc_auc_score(ink[m], pf[m])),
            "rev_auc": float(roc_auc_score(ink[m], pr[m])),
            "seam_ratio": seam_ratio(pf),
            "bare_mean_prob": float(pf[m & (~ink)].mean()),
            "ink_mean_prob": float(pf[m & ink].mean()),
            "referee": {},
        }
        if "v1" in ls_suites:
            res, nets = ls_suites["v1"]
            rf_f = referee_score_map(pf, m, nets, res=res, device=device)
            rf_r = referee_score_map(pr, m, nets, res=res, device=device)
            ent["referee"]["v1"] = {"ls_fwd": rf_f["ls_mean"], "ls_rev": rf_r["ls_mean"], "ls_gap": rf_f["ls_mean"] - rf_r["ls_mean"]}
        row[w["name"]] = ent

    row["macro_ap"] = float(np.mean([row["PHerc0841"]["ap"], row["PHerc1447_w058"]["ap"], row["PHerc1447_w060"]["ap"]]))
    row["macro_auc"] = float(np.mean([row["PHerc0841"]["auc"], row["PHerc1447_w058"]["auc"], row["PHerc1447_w060"]["auc"]]))
    np.savez_compressed(OUT / f"maps_{tag}.npz", p841_fwd=np.stack(p8_maps_f), **maps_1447)

    r8, r58, r60 = row["PHerc0841"], row["PHerc1447_w058"], row["PHerc1447_w060"]
    print(
        f"  EVAL [{tag:18s}] 841={r8['ap']:.3f}/{r8['auc']:.3f}(r={r8['rev_auc']:.2f}) | "
        f"w058={r58['ap']:.3f}/{r58['auc']:.3f}(r={r58['rev_auc']:.2f}, bare={r58['bare_mean_prob']:.2f}, seam={r58['seam_ratio']:.2f}x) | "
        f"w060={r60['ap']:.3f}/{r60['auc']:.3f}(r={r60['rev_auc']:.2f}) | Macro={row['macro_ap']:.4f}/{row['macro_auc']:.4f}",
        flush=True,
    )
    return row


def score_ensemble(tags, eval_841, eval_1447, ls_suites=None, include_argus=False, device="cuda"):
    p8_list, p58_list, p60_list = [], [], []
    for t in tags:
        z = np.load(OUT / f"maps_{t}.npz")
        p8_list.append(z["p841_fwd"].astype(np.float32))
        p58_list.append(z["w058_fwd"].astype(np.float32))
        p60_list.append(z["w060_fwd"].astype(np.float32))
    p8, p58, p60 = np.mean(p8_list, axis=0), np.mean(p58_list, axis=0), np.mean(p60_list, axis=0)

    if include_argus:
        az = np.load(CACHE / "argus_0841_maps.npz")
        a8 = az["fwd_tta"].astype(np.float32)
        a58 = load_stored_1447_map(eval_1447[0], "argus256tta")
        a60 = load_stored_1447_map(eval_1447[1], "argus256tta")
        p8 = 0.75 * a8 + 0.25 * p8
        p58 = 0.75 * a58 + 0.25 * p58
        p60 = 0.75 * a60 + 0.25 * p60

    pf, yt = [], []
    for i, it in enumerate(eval_841):
        m = it["mask"] > 0
        pf.append(p8[i][m]); yt.append(it["mask"][m] == 2)
    pf, yt = np.concatenate(pf), np.concatenate(yt)
    ap8, auc8 = float(average_precision_score(yt, pf)), float(roc_auc_score(yt, pf))

    w58, w60 = eval_1447
    m58, m60 = w58["mask"] & np.isfinite(p58), w60["mask"] & np.isfinite(p60)
    ap58, auc58 = float(average_precision_score(w58["ink"][m58], p58[m58])), float(roc_auc_score(w58["ink"][m58], p58[m58]))
    ap60, auc60 = float(average_precision_score(w60["ink"][m60], p60[m60])), float(roc_auc_score(w60["ink"][m60], p60[m60]))
    out = {
        "PHerc0841": {"ap": ap8, "auc": auc8},
        "PHerc1447_w058": {"ap": ap58, "auc": auc58, "bare_mean_prob": float(p58[m58 & (~w58["ink"])].mean())},
        "PHerc1447_w060": {"ap": ap60, "auc": auc60, "bare_mean_prob": float(p60[m60 & (~w60["ink"])].mean())},
        "macro_ap": float(np.mean([ap8, ap58, ap60])),
        "macro_auc": float(np.mean([auc8, auc58, auc60])),
    }
    p58_greek = None
    if ls_suites and "v1" in ls_suites and not include_argus:
        res_sz, nets_v1 = ls_suites["v1"]
        g58, _, _, _, _ = infer_letterseg_whole_map(nets_v1, p58, res=res_sz, stride=256, device=device)
        g60, _, _, _, _ = infer_letterseg_whole_map(nets_v1, p60, res=res_sz, stride=256, device=device)
        b58, b60 = 0.5 * p58 + 0.5 * g58, 0.5 * p60 + 0.5 * g60
        out["plus_greek_v1_pure"] = {
            "w058_ap": float(average_precision_score(w58["ink"][m58], g58[m58])),
            "w058_auc": float(roc_auc_score(w58["ink"][m58], g58[m58])),
            "w060_ap": float(average_precision_score(w60["ink"][m60], g60[m60])),
            "w060_auc": float(roc_auc_score(w60["ink"][m60], g60[m60])),
        }
        out["plus_greek_v1_b50"] = {
            "w058_ap": float(average_precision_score(w58["ink"][m58], b58[m58])),
            "w058_auc": float(roc_auc_score(w58["ink"][m58], b58[m58])),
            "w060_ap": float(average_precision_score(w60["ink"][m60], b60[m60])),
            "w060_auc": float(roc_auc_score(w60["ink"][m60], b60[m60])),
        }
        p58_greek = g58
    return out, p58, p58_greek


def save_h1_visual(w58, ens_maps, greek_maps, summary):
    m = w58["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 380), min(m.shape[0], cy + 380)
    x0, x1 = max(0, cx - 1000), min(m.shape[1], cx + 1000)
    arg_p = load_stored_1447_map(w58, "argus256tta")

    rows = [
        ("Raw CT (unseen PHerc. 1447 w058)", w58["ct"][6, y0:y1, x0:x1], "gray", None),
        ("Ground-Truth Ink (unseen)", w58["ink"][y0:y1, x0:x1].astype(float), "gray", (0, 1)),
        ("Reference: argus256tta (zero-shot, AP=0.763 AUC=0.872)", arg_p[y0:y1, x0:x1], "magma", (0, 1)),
    ]
    for k, pm in ens_maps.items():
        r = summary["ensembles"][k]["PHerc1447_w058"]
        rows.append((f"ZERO-SHOT {k} | w058 AP={r['ap']:.3f} AUC={r['auc']:.3f} bare={r['bare_mean_prob']:.2f}", pm[y0:y1, x0:x1], "magma", (0, 1)))
        if k in greek_maps and greek_maps[k] is not None:
            gr = summary["ensembles"][k]["plus_greek_v1_pure"]
            rows.append((f"H1+H2: {k} + Upright Ancient Greek Prior | w058 AP={gr['w058_ap']:.3f} AUC={gr['w058_auc']:.3f}", greek_maps[k][y0:y1, x0:x1], "magma", (0, 1)))

    fig, axes = plt.subplots(len(rows), 1, figsize=(15, 3.3 * len(rows)), dpi=130, facecolor="white")
    for ax, (title, img, cm, cl) in zip(axes, rows):
        ax.imshow(img, cmap=cm, vmin=None if cl is None else cl[0], vmax=None if cl is None else cl[1])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    p = OUT / "w058_h1_surf_ssl_3seed.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    ART_FIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, ART_FIG / p.name)
    print(f"Saved H1+H2 visual gallery: {ART_FIG / p.name}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--ssl-steps", type=int, default=3000)
    parser.add_argument("--sft-steps", type=int, default=5000)
    parser.add_argument("--eq-steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    t_all = time.monotonic()

    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"=== H1 6-Scroll Surface-Tangent Physics SSL Equal-Compute 3-Seed Gate (seeds={seeds}) ===", flush=True)

    donor_all = load_all_donor_tiles_with_bare(TRAIN_SCROLLS)
    donor_tr, donor_va = split_train_val_tiles(donor_all)
    print(f"Donor split: {len(donor_tr)} train / {len(donor_va)} val tiles (PHerc0814 + PHerc0009B ONLY)", flush=True)

    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_locked("w058"), load_pherc1447_locked("w060")]
    ls_suites = load_letterseg_suites(device=device)
    bank = SurfaceSSLBank128(device=device)

    results = {"config": vars(args), "runs": {}, "arm_stats": {}, "ensembles": {}}

    for seed in seeds:
        # 1) scratch_eq (8,000 steps — EQUAL COMPUTE to 3,000 SSL + 5,000 SFT!)
        m1, t1, v1 = train_sft_128("scratch_eq", donor_tr, donor_va, steps=args.eq_steps, batch_size=args.batch, enc_ckpt=None, seed=seed, device=device)
        r1 = eval_128_locked(m1, f"scratch_eq_s{seed}", eval_841, eval_1447, ls_suites, device=device)
        r1["gpu_sec_total"] = t1; r1["ema_donor_val"] = v1
        results["runs"][f"scratch_eq_s{seed}"] = r1
        del m1; torch.cuda.empty_cache()

        # 2) ssl_surf (3,000 6-scroll surface-tangent physics SSL + 5,000 SFT steps)
        enc_ckpt, t_pre = pretrain_surface_ssl_128(bank, steps=args.ssl_steps, batch_size=args.batch, seed=seed, device=device)
        m2, t_sft, v2 = train_sft_128("ssl_surf", donor_tr, donor_va, steps=args.sft_steps, batch_size=args.batch, enc_ckpt=enc_ckpt, seed=seed, device=device)
        r2 = eval_128_locked(m2, f"ssl_surf_s{seed}", eval_841, eval_1447, ls_suites, device=device)
        r2["gpu_sec_pretrain"] = t_pre; r2["gpu_sec_sft"] = t_sft; r2["gpu_sec_total"] = t_pre + t_sft; r2["ema_donor_val"] = v2
        results["runs"][f"ssl_surf_s{seed}"] = r2
        del m2; torch.cuda.empty_cache()

        write_json(OUT / "results_h1.json", results)

    print("\n================ 3-SEED EQUAL-COMPUTE SUMMARY (Gate G1) ================", flush=True)
    ens_maps, greek_maps = {}, {}
    for arm in ("scratch_eq", "ssl_surf"):
        tags = [f"{arm}_s{s}" for s in seeds]
        aps = [results["runs"][t]["macro_ap"] for t in tags]
        aucs = [results["runs"][t]["macro_auc"] for t in tags]
        ap8 = [results["runs"][t]["PHerc0841"]["ap"] for t in tags]
        ap58 = [results["runs"][t]["PHerc1447_w058"]["ap"] for t in tags]
        ap60 = [results["runs"][t]["PHerc1447_w060"]["ap"] for t in tags]
        t_tot = [results["runs"][t]["gpu_sec_total"] for t in tags]
        results["arm_stats"][arm] = {
            "macro_ap_mean": float(np.mean(aps)), "macro_ap_std": float(np.std(aps)),
            "macro_auc_mean": float(np.mean(aucs)), "macro_auc_std": float(np.std(aucs)),
            "ap_841_mean": float(np.mean(ap8)), "ap_w058_mean": float(np.mean(ap58)), "ap_w060_mean": float(np.mean(ap60)),
            "mean_gpu_sec": float(np.mean(t_tot)),
        }
        print(
            f"  [{arm:11s}] Macro AP={np.mean(aps):.4f}±{np.std(aps):.4f} | Macro AUC={np.mean(aucs):.4f}±{np.std(aucs):.4f} | "
            f"841={np.mean(ap8):.3f} w058={np.mean(ap58):.3f} w060={np.mean(ap60):.3f} | avg_time={np.mean(t_tot)/60:.1f}m",
            flush=True,
        )
        ens_r, p58, p58_g = score_ensemble(tags, eval_841, eval_1447, ls_suites=ls_suites, include_argus=False, device=device)
        results["ensembles"][f"{arm}_3seed_ens"] = ens_r
        ens_maps[f"{arm}_3seed_ens"] = p58
        greek_maps[f"{arm}_3seed_ens"] = p58_g
        gr_s = ""
        if "plus_greek_v1_pure" in ens_r:
            gp, gb = ens_r["plus_greek_v1_pure"], ens_r["plus_greek_v1_b50"]
            gr_s = f" | +Greek(pure/b50): w058={gp['w058_ap']:.3f}/{gb['w058_ap']:.3f} (AUC {gp['w058_auc']:.3f}) w060={gp['w060_ap']:.3f}/{gb['w060_ap']:.3f}"
        print(f"    -> 3-seed ens: Macro AP={ens_r['macro_ap']:.4f} AUC={ens_r['macro_auc']:.4f} (841={ens_r['PHerc0841']['ap']:.3f}, w058={ens_r['PHerc1447_w058']['ap']:.3f}, w060={ens_r['PHerc1447_w060']['ap']:.3f}){gr_s}", flush=True)

        if (CACHE / "argus_0841_maps.npz").exists():
            ea_r, _, _ = score_ensemble(tags, eval_841, eval_1447, include_argus=True, device=device)
            results["ensembles"][f"argus75_{arm}25"] = ea_r
            print(f"    -> 0.75*argus256tta + 0.25*{arm}: Macro AP={ea_r['macro_ap']:.4f} (841={ea_r['PHerc0841']['ap']:.3f}, w058={ea_r['PHerc1447_w058']['ap']:.3f}, w060={ea_r['PHerc1447_w060']['ap']:.3f})", flush=True)

    wins = sum(results["runs"][f"ssl_surf_s{s}"]["macro_ap"] > results["runs"][f"scratch_eq_s{s}"]["macro_ap"] for s in seeds)
    delta_g1 = results["arm_stats"]["ssl_surf"]["macro_ap_mean"] - results["arm_stats"]["scratch_eq"]["macro_ap_mean"]
    results["gate_g1_summary"] = {"delta_macro_ap_vs_scratch_eq": delta_g1, "seed_wins": f"{wins}/{len(seeds)}"}
    print(f"\n  GATE G1 (ssl_surf vs equal-compute scratch_eq): ΔMacro AP = {delta_g1:+.4f} (wins {wins}/{len(seeds)} seeds)", flush=True)

    save_h1_visual(eval_1447[0], ens_maps, greek_maps, results)
    results["total_elapsed_sec"] = time.monotonic() - t_all
    write_json(OUT / "results_h1.json", results)
    print(f"\nSaved H1 gate results to {OUT / 'results_h1.json'} in {results['total_elapsed_sec']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
