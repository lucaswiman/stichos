"""Controlled wide+thick dense segmentation & attention-adapter experiment on unseen scrolls PHerc0841 & PHerc1447."""

import argparse
import copy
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
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plane_scale_probe import load_net as load_v1_net
from plane_scale_train import write_json
from plane_ssl import ROOT, init
from wide_dense_pretrain import OUT, STUDIO, TRAIN_SCROLLS, WideDenseViT

V1_DIR = ROOT / "outputs/foundation/plane_convergence/patient"


def prepare_tile_inputs_16(raw_chw, q10, iqr):
    """Build (2, 16, H, W) tensor from (16, H, W) raw float tensor: [patch-norm, tile-anchored]."""
    mu = raw_chw.mean((-3, -2, -1), keepdim=True)
    sd = raw_chw.std((-3, -2, -1), keepdim=True).clamp_min(1.0)
    clean = ((raw_chw - mu) / sd).clamp(-6.0, 6.0)
    cal = ((raw_chw - q10) / iqr).clamp(-3.0, 5.0)
    return torch.stack((clean, cal), dim=-4)  # (..., 2, 16, H, W)


def load_supervised_studio_tiles(scrolls, max_tiles_per_scroll=160, seed=42):
    """Load supervised 512x512x16 tiles + exact 512x512 masks (0=unknown, 1=bare, 2=ink) across datasets."""
    rng = np.random.default_rng(seed)
    items = []
    for scroll in scrolls:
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
        per_ds = max(1, math.ceil(max_tiles_per_scroll / max(1, len(ds_list))))
        loaded = 0
        for d in ds_list:
            if loaded >= max_tiles_per_scroll:
                break
            ct = np.load(d / "ct-tiles.npy", mmap_mode="r")
            tiles = np.load(d / "tiles.npy")
            lab_full = np.load(d / "labels.npy", mmap_mode="r")
            cand = []
            for ti, (y0, x0) in enumerate(tiles):
                m = lab_full[y0 : y0 + 512, x0 : x0 + 512]
                c1 = int((m == 1).sum())
                c2 = int((m == 2).sum())
                if c1 + c2 >= 4000 and c1 >= 500 and c2 >= 500:
                    cand.append(ti)
            if not cand:
                continue
            rng.shuffle(cand)
            for ti in cand[: min(per_ds + 1, max_tiles_per_scroll - loaded)]:
                y0, x0 = tiles[ti]
                ct_tile = np.ascontiguousarray(np.asarray(ct[ti], dtype=np.uint8).transpose(2, 0, 1))  # (16, 512, 512)
                raw_m = np.asarray(lab_full[y0 : y0 + 512, x0 : x0 + 512], dtype=np.uint8)
                if raw_m.shape != (512, 512):
                    m_tile = np.zeros((512, 512), dtype=np.uint8)
                    m_tile[: raw_m.shape[0], : raw_m.shape[1]] = raw_m
                else:
                    m_tile = np.ascontiguousarray(raw_m)
                sub = ct_tile[:, ::4, ::4].astype(np.float32)
                q10, q90 = np.quantile(sub, [0.10, 0.90])
                iqr = max(float(q90 - q10), 15.0)
                # Precompute valid crop centers that contain both bare & ink pixels!
                # Downsample 512->32 (16px bins) to quickly find ink-bearing regions
                has_sup = (m_tile > 0).reshape(32, 16, 32, 16).any((1, 3))
                ys, xs = np.nonzero(has_sup[3:29, 3:29])  # keep 48px border for 96x96 crop!
                if len(ys) == 0:
                    continue
                anchors = np.stack(((ys + 3) * 16 + 8, (xs + 3) * 16 + 8), axis=-1)
                items.append(
                    {
                        "scroll": scroll,
                        "dataset": d.name,
                        "ct": ct_tile,
                        "mask": m_tile,
                        "q10": float(q10),
                        "iqr": iqr,
                        "anchors": anchors,
                    }
                )
                loaded += 1
                if loaded >= max_tiles_per_scroll:
                    break
        print(f"  Loaded {loaded} supervised mixed tiles for {scroll} (across {len(ds_list)} datasets)", flush=True)
    return items


def load_pherc1447_winding(w):
    """Load PHerc1447 winding w058 or w060 cropped cleanly around its certainty mask."""
    ct = np.load(ROOT / f"data/pherc1447_ymn_{w}/ct96.npy", mmap_mode="r")
    lb = np.load(ROOT / f"data/pherc1447_ymn_{w}/lab96.npy", mmap_mode="r")
    msk_png = np.array(Image.open(ROOT / f"data/pherc1447_labels/{w}_mask.png"))
    if msk_png.ndim == 3:
        msk_png = msk_png[..., 0]
    h, ww = ct.shape[:2]
    msk96 = cv2.resize((msk_png > 127).astype(np.uint8), (ww, h), interpolation=cv2.INTER_NEAREST) > 0
    ys, xs = np.nonzero(msk96)
    pad = 48
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(ww, int(xs.max()) + pad)
    ct_crop = np.ascontiguousarray(np.asarray(ct[y0:y1, x0:x1], dtype=np.uint8).transpose(2, 0, 1))  # (16, H, W)
    ink_crop = np.asarray(lb[y0:y1, x0:x1] > 0.5, dtype=bool)
    msk_crop = np.asarray(msk96[y0:y1, x0:x1], dtype=bool)
    sub = ct_crop[:, ::4, ::4].astype(np.float32)
    q10, q90 = np.quantile(sub, [0.10, 0.90])
    iqr = max(float(q90 - q10), 15.0)
    print(f"  Loaded PHerc1447 {w}: crop={ct_crop.shape}, masked_px={msk_crop.sum():,}, ink_prev={ink_crop[msk_crop].mean():.3f}", flush=True)
    return {"name": f"PHerc1447_{w}", "ct": ct_crop, "ink": ink_crop, "mask": msk_crop, "q10": float(q10), "iqr": iqr}


def sample_dense_batch(train_items, batch_size, rng, device, continuous_rot=True):
    """Sample balanced crops from PHerc0814 & PHerc0009B with continuous 360-deg or 90-deg rotations + scan-transfer aug."""
    by_scroll = {}
    for idx, it in enumerate(train_items):
        by_scroll.setdefault(it["scroll"], []).append(idx)
    scroll_names = sorted(by_scroll)

    raw96 = np.empty((batch_size, 16, 96, 96), dtype=np.uint8)
    lab96 = np.empty((batch_size, 1, 96, 96), dtype=np.float32)
    q10s = np.empty((batch_size, 1, 1, 1), dtype=np.float32)
    iqrs = np.empty((batch_size, 1, 1, 1), dtype=np.float32)

    for i in range(batch_size):
        sc = scroll_names[i % len(scroll_names)]
        it = train_items[by_scroll[sc][int(rng.integers(len(by_scroll[sc])))]]
        cy, cx = it["anchors"][int(rng.integers(len(it["anchors"])))]
        cy = int(np.clip(cy + rng.integers(-12, 13), 48, 512 - 48))
        cx = int(np.clip(cx + rng.integers(-12, 13), 48, 512 - 48))
        raw96[i] = it["ct"][:, cy - 48 : cy + 48, cx - 48 : cx + 48]
        lab96[i, 0] = it["mask"][cy - 48 : cy + 48, cx - 48 : cx + 48]
        q10s[i, 0, 0, 0] = it["q10"]
        iqrs[i, 0, 0, 0] = it["iqr"]

    ct_t = torch.from_numpy(raw96).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab96).to(device, dtype=torch.float32)
    q10_t = torch.from_numpy(q10s).to(device)
    iqr_t = torch.from_numpy(iqrs).to(device)

    # Orientation augmentation (NO z-flip!)
    if continuous_rot:
        angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=batch_size), device=device, dtype=torch.float32)
    else:
        angles = torch.as_tensor(rng.integers(0, 4, size=batch_size) * (math.pi / 2.0), device=device, dtype=torch.float32)
    fh = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)
    fv = torch.as_tensor(rng.random(batch_size) < 0.5, device=device)

    scale = 64.0 / 96.0
    c = torch.cos(angles) * scale
    s = torch.sin(angles) * scale
    sx = torch.where(fh, -1.0, 1.0)
    sy = torch.where(fv, -1.0, 1.0)
    theta = torch.zeros(batch_size, 2, 3, device=device, dtype=torch.float32)
    theta[:, 0, 0] = c * sx
    theta[:, 0, 1] = -s * sy
    theta[:, 1, 0] = s * sx
    theta[:, 1, 1] = c * sy
    grid = F.affine_grid(theta, (batch_size, 1, 64, 64), align_corners=False)

    ct64 = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    lb64 = F.grid_sample(lb_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()

    # Mild depth jitter (+-1 plane shift on 40% of batch, replicate border; NEVER flip depth!)
    shifts = rng.choice([-1, 0, 0, 0, 1], size=batch_size)
    for i, sh in enumerate(shifts):
        if sh == 1:
            ct64[i] = torch.cat((ct64[i, 1:], ct64[i, -1:]), dim=0)
        elif sh == -1:
            ct64[i] = torch.cat((ct64[i, :1], ct64[i, :-1]), dim=0)

    # Scan-transfer photometric augmentation (random gain/offset/noise before normalizing)
    gain = torch.as_tensor(rng.uniform(0.82, 1.18, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    bias = torch.as_tensor(rng.uniform(-12.0, 12.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    ct64 = (ct64 * gain + bias + torch.randn_like(ct64) * 3.0).clamp(0.0, 255.0)

    x = prepare_tile_inputs_16(ct64, q10_t, iqr_t)  # (B, 2, 16, 64, 64)
    return x, lb64


class WideInkSegmenter(nn.Module):
    """Wraps WideDenseViT with configurable adapter: linear, attention-adapter, top-2 unfrozen, or full."""

    def __init__(self, backbone, mode):
        super().__init__()
        self.backbone = backbone
        self.mode = mode
        w = backbone.width

        if mode == "frozen_linear":
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.adapter = None
            self.head = nn.Conv2d(w, 1, kernel_size=1)
        elif mode in ("attn_adapter", "attn_adapter_rot90"):
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            # Trainable Transformer Attention Adapter layer over the 16x16=256 spatial tokens!
            self.adapter = nn.TransformerEncoderLayer(
                w, 6, w * 3, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
            )
            self.adapter_norm = nn.LayerNorm(w)
            self.head = nn.Sequential(
                nn.Conv2d(w, 64, 3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(64, 32, 3, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(32, 1, 3, padding=1),
            )
        elif mode in ("unfreeze_top2", "scratch"):
            if mode == "unfreeze_top2":
                for p in self.backbone.parameters():
                    p.requires_grad_(False)
                for blk in self.backbone.blocks[-2:]:
                    for p in blk.parameters():
                        p.requires_grad_(True)
                for p in self.backbone.norm.parameters():
                    p.requires_grad_(True)
            self.adapter = None
            self.head = nn.Sequential(
                nn.Conv2d(w, 64, 3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(64, 32, 3, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(32, 1, 3, padding=1),
            )
        else:
            raise ValueError(mode)

    def forward(self, x):
        if self.mode in ("frozen_linear", "attn_adapter", "attn_adapter_rot90"):
            with torch.no_grad():
                tok = self.backbone.encode_tokens(x)
        else:
            tok = self.backbone.encode_tokens(x)
        if self.adapter is not None:
            tok = self.adapter_norm(tok + self.adapter(tok))
        grid = tok.transpose(1, 2).reshape(-1, self.backbone.width, 16, 16)
        out = self.head(grid)
        if out.shape[-1] != 64:
            out = F.interpolate(out, (64, 64), mode="bilinear", align_corners=False)
        return out[:, 0]  # (B, 64, 64)


def masked_bce_dice(logits, labels):
    """Masked per-pixel BCE + soft Dice ONLY on supervised pixels (label in {1, 2}; 0=ignore)."""
    valid = labels > 0
    if valid.sum() == 0:
        return logits.sum() * 0.0
    target = (labels == 2).float()
    bce = F.binary_cross_entropy_with_logits(logits[valid], target[valid])
    prob = torch.sigmoid(logits) * valid.float()
    tgt = target * valid.float()
    inter = (prob * tgt).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + tgt.sum() + 1.0)
    return bce + 0.5 * dice


@torch.inference_mode()
def infer_dense_map_wide(model, ct_16hw, q10, iqr, stride=32, batch_size=32, device="cuda"):
    """Sliding-window dense inference with Hann blending + 4-way TTA on any (16, H, W) surface stack."""
    model.eval()
    _, h, w = ct_16hw.shape
    pad = 16
    ct_pad = np.pad(ct_16hw, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    hp, wp = ct_pad.shape[1], ct_pad.shape[2]
    ys = list(range(0, max(1, hp - 64 + 1), stride))
    if ys[-1] + 64 < hp:
        ys.append(hp - 64)
    xs = list(range(0, max(1, wp - 64 + 1), stride))
    if xs[-1] + 64 < wp:
        xs.append(wp - 64)

    win = np.hanning(64).astype(np.float32)
    win2d = np.outer(win, win) + 1e-3
    acc = np.zeros((hp, wp), dtype=np.float32)
    wgt = np.zeros((hp, wp), dtype=np.float32)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        batch_c = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 64, x : x + 64] for y, x in batch_c]).astype(np.float32)
        t = torch.from_numpy(arr).to(device)
        x_in = prepare_tile_inputs_16(t, q10, iqr)
        # 4-way rotation TTA
        pred = torch.zeros((len(batch_c), 64, 64), device=device, dtype=torch.float32)
        for k in range(4):
            with torch.autocast("cuda", torch.bfloat16):
                pk = model(x_in.rot90(k, (-2, -1)))
            pred += pk.float().rot90(-k, (-2, -1))
        pred = (pred / 4.0).cpu().numpy()
        for (y, x), p in zip(batch_c, pred, strict=True):
            acc[y : y + 64, x : x + 64] += p * win2d
            wgt[y : y + 64, x : x + 64] += win2d
    out = acc / np.maximum(wgt, 1e-6)
    return out[pad : pad + h, pad : pad + w]


def train_and_eval_narrow_baseline(train_items, eval_841, eval_1447, device="cuda"):
    """Old geometry baseline: 3x24x24 center-only binary linear readout on frozen v1_med_100800."""
    print("\n=== ARM 0: narrow_3x24_center (OLD 3x24x24 center-binary baseline on v1_med_100800) ===", flush=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    net = load_v1_net("medium", V1_DIR / "medium_decay_100800.pt", device).eval()
    # Sample 16,000 balanced center pixels (8,000 PHerc0814 + 8,000 PHerc0009B) from the exact same train_items
    rng = np.random.default_rng(777)
    by_sc = {}
    for i, it in enumerate(train_items):
        by_sc.setdefault(it["scroll"], []).append(i)
    patches, ys_lbl = [], []
    # 3 planes around center: indices (6, 8, 10) = (-18.7, 0.0, +18.7 um) matching v1's (-19.2, 0, +19.2 um)!
    for sc in sorted(by_sc):
        got = 0
        while got < 8000:
            it = train_items[by_sc[sc][int(rng.integers(len(by_sc[sc])))]]
            m = it["mask"][12:-12, 12:-12]
            pos = np.argwhere(m == 2)
            neg = np.argwhere(m == 1)
            for arr_pts, yv in ((pos, 1), (neg, 0)):
                if len(arr_pts) == 0:
                    continue
                k = min(20, len(arr_pts))
                sel = arr_pts[rng.choice(len(arr_pts), k, replace=False)] + 12
                for y, x in sel:
                    p = it["ct"][[6, 8, 10], y - 12 : y + 12, x - 12 : x + 12].astype(np.float32)
                    mu, sd = p.mean(), max(float(p.std()), 1.0)
                    patches.append(np.clip((p - mu) / sd, -6.0, 6.0))
                    ys_lbl.append(yv)
                    got += 1
                    if got >= 8000:
                        break
    X_raw = np.stack(patches[:16000])
    Y = np.array(ys_lbl[:16000])

    @torch.inference_mode()
    def enc_v1(arr):
        out = []
        for i in range(0, len(arr), 256):
            p = torch.from_numpy(arr[i : i + 256]).to(device)
            views = []
            for r in range(4):
                f = net.features(p.rot90(r, (-2, -1)))
                views.append(torch.cat([f[:, :, 5:7, 5:7].mean((2, 3)), f[:, :, 3:9, 3:9].mean((2, 3)), f.mean((2, 3))], 1))
            out.append(torch.stack(views).mean(0).cpu().numpy())
        return np.concatenate(out)

    F_tr = enc_v1(X_raw)
    sc_tr = StandardScaler().fit(F_tr)
    clf = LogisticRegression(C=0.01, max_iter=600).fit(sc_tr.transform(F_tr), Y)
    w_lin = clf.coef_[0] / sc_tr.scale_
    b_lin = float(clf.intercept_[0] - sc_tr.mean_ @ w_lin)

    # Evaluate on a dense stride-4 grid of PHerc0841 & PHerc1447 (interpolated to full res for exact pixel comparison)
    def eval_canvas(ct_16hw, valid_mask, ink_mask, stride=8):
        _, h, w = ct_16hw.shape
        ys = np.arange(12, h - 12, stride)
        xs = np.arange(12, w - 12, stride)
        pts = [(y, x) for y in ys for x in xs if valid_mask[y, x]]
        if not pts:
            return None, None
        ps = []
        for y, x in pts:
            p = ct_16hw[[6, 8, 10], y - 12 : y + 12, x - 12 : x + 12].astype(np.float32)
            mu, sd = p.mean(), max(float(p.std()), 1.0)
            ps.append(np.clip((p - mu) / sd, -6.0, 6.0))
        scores = enc_v1(np.stack(ps)) @ w_lin + b_lin
        truth = np.array([ink_mask[y, x] for y, x in pts], dtype=bool)
        return scores, truth

    s841, t841 = [], []
    for it in eval_841:
        sc_p, tr_p = eval_canvas(it["ct"], it["mask"] > 0, it["mask"] == 2, stride=12)
        if sc_p is not None:
            s841.append(sc_p)
            t841.append(tr_p)
    s841, t841 = np.concatenate(s841), np.concatenate(t841)
    res = {
        "PHerc0841": {
            "ap": float(average_precision_score(t841, s841)),
            "auc": float(roc_auc_score(t841, s841)),
            "prev": float(t841.mean()),
        }
    }
    for w_item in eval_1447:
        sc_p, tr_p = eval_canvas(w_item["ct"], w_item["mask"], w_item["ink"], stride=12)
        sc_rev, _ = eval_canvas(w_item["ct"][::-1].copy(), w_item["mask"], w_item["ink"], stride=12)
        res[w_item["name"]] = {
            "ap": float(average_precision_score(tr_p, sc_p)),
            "auc": float(roc_auc_score(tr_p, sc_p)),
            "rev_auc_null": float(roc_auc_score(tr_p, sc_rev)),
            "prev": float(tr_p.mean()),
        }
    print(
        f"  [narrow_3x24_center] PHerc0841 AP={res['PHerc0841']['ap']:.3f} AUC={res['PHerc0841']['auc']:.3f} | "
        f"1447_w058 AP={res['PHerc1447_w058']['ap']:.3f} AUC={res['PHerc1447_w058']['auc']:.3f} (rev={res['PHerc1447_w058']['rev_auc_null']:.3f}) | "
        f"1447_w060 AP={res['PHerc1447_w060']['ap']:.3f} AUC={res['PHerc1447_w060']['auc']:.3f} (rev={res['PHerc1447_w060']['rev_auc_null']:.3f})",
        flush=True,
    )
    return res


def train_and_eval_wide_arm(mode, pretrain_ckpt, train_items, eval_841, eval_1447, steps=3000, batch_size=32, device="cuda"):
    print(f"\n=== WIDE ARM: {mode} (steps={steps}) ===", flush=True)
    init(31)
    backbone = WideDenseViT(width=192, depth=6, heads=6)
    if mode != "scratch":
        backbone.load_state_dict(torch.load(pretrain_ckpt, map_location="cpu", weights_only=True))
    model = WideInkSegmenter(backbone, mode).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Differential LR when backbone parameters are unfrozen
    if mode == "unfreeze_top2":
        opt = torch.optim.AdamW(
            [
                {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 1.2e-4},
                {"params": list(model.head.parameters()), "lr": 6e-4},
            ],
            weight_decay=0.02,
            fused=True,
        )
    elif mode == "scratch":
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.02, fused=True)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6e-4, weight_decay=0.02, fused=True)

    warmup = 200
    base_lrs = [g["lr"] for g in opt.param_groups]
    rng = np.random.default_rng(2026)
    continuous_rot = (mode != "attn_adapter_rot90")

    t0 = time.monotonic()
    losses = []
    for step in range(1, steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g, blr in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = blr * scale
        model.train()
        if mode in ("frozen_linear", "attn_adapter", "attn_adapter_rot90"):
            model.backbone.eval()
        x, lb = sample_dense_batch(train_items, batch_size, rng, device, continuous_rot=continuous_rot)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x)
            loss = masked_bce_dice(logits, lb)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 1000 == 0 or step == steps:
            print(f"  [{mode}] step={step:4d}/{steps} ({time.monotonic() - t0:5.1f}s) loss={np.mean(losses[-200:]):.4f} trainable={trainable:,}", flush=True)

    # Evaluate zero-shot on unseen scroll PHerc0841 (full 512x512 dense pixel evaluation!)
    preds_841, truth_841 = [], []
    for it in eval_841:
        pmap = infer_dense_map_wide(model, it["ct"], it["q10"], it["iqr"], stride=32, device=device)
        m = it["mask"] > 0
        preds_841.append(pmap[m])
        truth_841.append(it["mask"][m] == 2)
    p841 = np.concatenate(preds_841)
    t841 = np.concatenate(truth_841)
    res = {
        "trainable_params": int(trainable),
        "PHerc0841": {
            "ap": float(average_precision_score(t841, p841)),
            "auc": float(roc_auc_score(t841, p841)),
            "prev": float(t841.mean()),
            "n_pixels": int(len(t841)),
        },
    }

    # Evaluate zero-shot on unseen scroll PHerc1447 (w058 & w060, BOTH right order AND reversed-depth null!)
    viz_map_w058 = None
    for w_item in eval_1447:
        pmap = infer_dense_map_wide(model, w_item["ct"], w_item["q10"], w_item["iqr"], stride=32, device=device)
        pmap_rev = infer_dense_map_wide(model, w_item["ct"][::-1].copy(), w_item["q10"], w_item["iqr"], stride=32, device=device)
        m = w_item["mask"]
        res[w_item["name"]] = {
            "ap": float(average_precision_score(w_item["ink"][m], pmap[m])),
            "auc": float(roc_auc_score(w_item["ink"][m], pmap[m])),
            "rev_auc_null": float(roc_auc_score(w_item["ink"][m], pmap_rev[m])),
            "rev_ap_null": float(average_precision_score(w_item["ink"][m], pmap_rev[m])),
            "prev": float(w_item["ink"][m].mean()),
            "n_pixels": int(m.sum()),
        }
        if w_item["name"] == "PHerc1447_w058":
            viz_map_w058 = pmap

    print(
        f"  [{mode:20s}] PHerc0841 AP={res['PHerc0841']['ap']:.3f} AUC={res['PHerc0841']['auc']:.3f} | "
        f"1447_w058 AP={res['PHerc1447_w058']['ap']:.3f} AUC={res['PHerc1447_w058']['auc']:.3f} (rev={res['PHerc1447_w058']['rev_auc_null']:.3f}) | "
        f"1447_w060 AP={res['PHerc1447_w060']['ap']:.3f} AUC={res['PHerc1447_w060']['auc']:.3f} (rev={res['PHerc1447_w060']['rev_auc_null']:.3f})",
        flush=True,
    )
    torch.save(model.state_dict(), OUT / f"seg_{mode}.pt")
    return res, viz_map_w058


def save_comparison_figure(w058_item, viz_maps, results, out_path):
    """Save clean side-by-side ink map comparison on unseen scroll PHerc1447 w058."""
    # Crop a crisp 768x1280 sub-region inside the certainty mask with dense letters
    m = w058_item["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 384), min(m.shape[0], cy + 384)
    x0, x1 = max(0, cx - 640), min(m.shape[1], cx + 640)

    panels = [
        ("Raw CT (center plane)", w058_item["ct"][8, y0:y1, x0:x1], "gray", None),
        ("Ground-truth ink (w058)", w058_item["ink"][y0:y1, x0:x1].astype(float), "gray", None),
    ]
    for mode, label in [
        ("frozen_linear", "Frozen + 1x1 Linear"),
        ("attn_adapter", "Frozen + Attention Adapter"),
        ("unfreeze_top2", "Unfreeze Top-2 Attn"),
        ("scratch", "Matched Scratch (No Pretrain)"),
    ]:
        if mode in viz_maps and viz_maps[mode] is not None:
            r = results[mode]["PHerc1447_w058"]
            prob = 1.0 / (1.0 + np.exp(-np.clip(viz_maps[mode][y0:y1, x0:x1], -10, 10)))
            panels.append((f"{label}\nAUC={r['auc']:.3f} AP={r['ap']:.3f} (rev={r['rev_auc_null']:.2f})", prob, "magma", (0, 1)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), dpi=140)
    for ax, (title, img, cmap, clim) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap, vmin=None if clim is None else clim[0], vmax=None if clim is None else clim[1])
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Zero-shot transfer to unseen scroll PHerc. 1447 (w058) — trained on PHerc0814 + PHerc0009B only", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visual comparison to {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrain-ckpt", type=Path, default=OUT / "wide_vit_8000.pt")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    print("Loading supervised training tiles (PHerc0814 + PHerc0009B) and unseen test scrolls (PHerc0841 + PHerc1447)...", flush=True)
    train_items = load_supervised_studio_tiles(TRAIN_SCROLLS, max_tiles_per_scroll=150, seed=42)
    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_winding("w058"), load_pherc1447_winding("w060")]

    results = {}
    results["narrow_3x24_center"] = train_and_eval_narrow_baseline(train_items, eval_841, eval_1447)

    viz_maps = {}
    for mode in ("frozen_linear", "attn_adapter", "attn_adapter_rot90", "unfreeze_top2", "scratch"):
        res, vmap = train_and_eval_wide_arm(
            mode, args.pretrain_ckpt, train_items, eval_841, eval_1447, steps=args.steps, batch_size=args.batch
        )
        results[mode] = res
        viz_maps[mode] = vmap

    write_json(OUT / "wide_dense_results.json", results)
    save_comparison_figure(eval_1447[0], viz_maps, results, OUT / "comparison_1447_w058.png")
    print(f"\nSaved all results to {OUT / 'wide_dense_results.json'}", flush=True)


if __name__ == "__main__":
    main()
