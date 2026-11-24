"""Wide + thick (16 x 64 x 64) 3D-stem ViT pretraining on unlabeled CT + training-scroll surfaces."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plane_scale_corpus import OUT as SCALE_CORPUS
from plane_scale_train import write_json
from plane_ssl import ROOT, init

OUT = ROOT / "outputs/foundation/wide_dense"
STUDIO = ROOT / "data/studio-training-data/donor-studio-resunet-scratch-20260926/prepared"
TRAIN_SCROLLS = ("PHerc0814", "PHerc0009B")
EXCLUDED_SCROLLS = ("PHerc0841", "PHerc1447", "PHerc1451")


class WideDenseViT(nn.Module):
    """16x64x64 (~150 x 600 x 600 um) depth-preserving transformer with 16x16 (37.4 um) spatial tokens."""

    def __init__(self, width=192, depth=6, heads=6):
        super().__init__()
        self.width = width
        # 2 input channels per voxel: [patch-normalized texture, robust-anchored calibrated intensity]
        # Preserves signed depth order across all 16 planes (16 -> 8 depth bins, 64x64 -> 16x16 spatial)
        self.stem3d = nn.Sequential(
            nn.Conv3d(2, 24, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=1),
            nn.GroupNorm(6, 24),
            nn.GELU(),
            nn.Conv3d(24, 32, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(32 * 8, width, kernel_size=1),
            nn.GroupNorm(8, width),
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.mask_token, std=0.02)
        self.position = nn.Parameter(torch.zeros(1, 256, width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    width * 3,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(width)

        # Pretraining reconstruction heads (predicting 16x16 targets; discarded downstream)
        self.head_depth = nn.Conv2d(width, 16, 1)  # full 16-plane signed depth profile
        self.head_tex = nn.Conv2d(width, 6, 1)  # center relief, high-pass, grad, z-asym
        self.head_cal = nn.Conv2d(width, 4, 1)  # calibrated density & gap profile

    def encode_tokens(self, x, token_mask=None):
        # x: (B, 2, 16, 64, 64)
        h = self.stem3d(x)  # (B, 32, 8, 16, 16)
        b, c, d, hh, ww = h.shape
        h = self.proj(h.reshape(b, c * d, hh, ww))  # (B, width, 16, 16)
        tok = h.flatten(2).transpose(1, 2)  # (B, 256, width)
        if token_mask is not None:
            tok = torch.where(token_mask.unsqueeze(-1), self.mask_token, tok)
        tok = tok + self.position
        for blk in self.blocks:
            tok = blk(tok)
        return self.norm(tok)  # (B, 256, width)

    def forward_grid(self, x, token_mask=None):
        tok = self.encode_tokens(x, token_mask=token_mask)
        return tok.transpose(1, 2).reshape(-1, self.width, 16, 16)


def block_mask_16(batch_size, device, ratio=0.45):
    """Contiguous 2D block mask on the 16x16 token grid."""
    mask = torch.zeros(batch_size, 16, 16, dtype=torch.bool, device=device)
    target = int(round(256 * ratio))
    yy = torch.arange(16, device=device)[None, :, None]
    xx = torch.arange(16, device=device)[None, None, :]
    for _ in range(18):
        bh = torch.randint(2, 6, (batch_size,), device=device)
        bw = torch.randint(2, 6, (batch_size,), device=device)
        y0 = (torch.rand(batch_size, device=device) * (16 - bh + 1)).long()
        x0 = (torch.rand(batch_size, device=device) * (16 - bw + 1)).long()
        box = (yy >= y0[:, None, None]) & (yy < (y0 + bh)[:, None, None]) & (
            xx >= x0[:, None, None]
        ) & (xx < (x0 + bw)[:, None, None])
        need = mask.flatten(1).sum(1) < target
        mask = torch.where(need[:, None, None], mask | box, mask)
    return mask.flatten(1)  # (B, 256)


def rotate_crop_16x64(patches96, angles_rad, flip_h, flip_v):
    """Continuously rotate (B, D, 96, 96) -> inscribed (B, D, 64, 64) with zero padding artifacts."""
    b = patches96.shape[0]
    scale = 64.0 / 96.0
    c = torch.cos(angles_rad) * scale
    s = torch.sin(angles_rad) * scale
    sx = torch.where(flip_h, -1.0, 1.0)
    sy = torch.where(flip_v, -1.0, 1.0)
    # 2x3 affine matrix mapping output [-1,1]^2 (64x64) -> input [-1,1]^2 (96x96)
    theta = torch.zeros(b, 2, 3, device=patches96.device, dtype=torch.float32)
    theta[:, 0, 0] = c * sx
    theta[:, 0, 1] = -s * sy
    theta[:, 1, 0] = s * sx
    theta[:, 1, 1] = c * sy
    grid = F.affine_grid(theta, (b, 1, 64, 64), align_corners=False)
    return F.grid_sample(patches96.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


class UnlabeledWideBank:
    """Combines 21 coarse unlabeled Cartesian scrolls + unlabeled training-scroll surface tiles (ZERO held-out scrolls)."""

    def __init__(self, max_surface_tiles=360, device="cuda"):
        self.device = torch.device(device)
        # 1) Load 21 coarse unlabeled Cartesian scrolls (pitch >= 7 um, EXCLUDING PHerc0841/1447/1451)
        audit = json.loads((SCALE_CORPUS / "audit.json").read_text())["scrolls"]
        self.cart_ct_chunks = []
        self.cart_pitches = []
        self.cart_q10 = []
        self.cart_iqr = []
        self.cart_val_flags = []
        self.cart_by_scroll = [[], []]  # train, val indices into cart_ct_chunks

        for stem, meta in sorted(audit.items()):
            if meta["pitch_um"] < 7.0 or any(stem.startswith(ex) for ex in EXCLUDED_SCROLLS):
                continue
            with np.load(SCALE_CORPUS / f"{stem}.npz") as d:
                raw = d["ct"]
                lengths = d["lengths"]
                shapes = d["shapes"]
                sub = raw[:: max(1, len(raw) // 100000)].astype(np.float32)
                q10, q90 = np.quantile(sub, [0.10, 0.90])
                iqr = max(float(q90 - q10), 15.0)
                offsets = np.r_[0, np.cumsum(lengths[:-1])]
                tr_list, va_list = [], []
                for ci in range(len(shapes)):
                    s = tuple(int(v) for v in shapes[ci])
                    if min(s) < 76:  # need room for rotated 64x64x16 slab
                        continue
                    arr = raw[offsets[ci] : offsets[ci] + lengths[ci]].reshape(s)
                    idx = len(self.cart_ct_chunks)
                    self.cart_ct_chunks.append(arr)
                    self.cart_pitches.append(float(meta["pitch_um"]))
                    self.cart_q10.append(float(q10))
                    self.cart_iqr.append(iqr)
                    if ci % 6 == 0:
                        va_list.append(idx)
                    else:
                        tr_list.append(idx)
                if tr_list:
                    self.cart_by_scroll[0].append(tr_list)
                if va_list:
                    self.cart_by_scroll[1].append(va_list)

        print(
            f"Loaded {len(self.cart_ct_chunks)} Cartesian chunks across {len(self.cart_by_scroll[0])} unlabeled scrolls "
            f"(excluded {EXCLUDED_SCROLLS})",
            flush=True,
        )

        # 2) Load unlabeled 512x512x16 surface tiles from PHerc0814 & PHerc0009B ONLY (never PHerc0841!)
        rng = np.random.default_rng(12345)
        self.surf_tiles = [[], []]  # train, val: list of (ct_16x512x512 uint8, q10, iqr)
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
                take = min(max(2, per_scroll // max(1, len(ds_list) // 2)), len(ct), per_scroll - loaded)
                picks = rng.choice(len(ct), size=take, replace=False)
                is_val = (di % 8 == 0)
                for p in picks:
                    tile = np.asarray(ct[p], dtype=np.uint8)  # (512, 512, 16)
                    if (tile > 0).mean() < 0.25:
                        continue
                    tile_chw = np.ascontiguousarray(tile.transpose(2, 0, 1))  # (16, 512, 512)
                    sub = tile_chw[:, ::4, ::4].astype(np.float32)
                    q10, q90 = np.quantile(sub, [0.10, 0.90])
                    iqr = max(float(q90 - q10), 15.0)
                    self.surf_tiles[int(is_val)].append((tile_chw, float(q10), iqr))
                    loaded += 1
        print(
            f"Loaded {len(self.surf_tiles[0])} train + {len(self.surf_tiles[1])} val unlabeled surface tiles from {TRAIN_SCROLLS}",
            flush=True,
        )

        # Precompute 3D sampling grid offsets in microns for Cartesian slabs (16 x 64 x 64 at 9.36 um)
        z_um = (np.arange(16, dtype=np.float32) - 8.0) * 9.36
        xy_um = (np.arange(64, dtype=np.float32) - 31.5) * 9.36
        zz, yy, xx = np.meshgrid(z_um, xy_um, xy_um, indexing="ij")
        self.cart_grid_um = torch.from_numpy(np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)).to(self.device)

    @torch.no_grad()
    def sample_batch(self, batch_size, valid, rng):
        n_surf = batch_size // 2
        n_cart = batch_size - n_surf

        # A) Sample n_surf surface crops (96x96 -> continuous 360-deg rotated 64x64)
        pool = self.surf_tiles[int(valid)]
        surf_raw96 = np.empty((n_surf, 16, 96, 96), dtype=np.uint8)
        surf_q10 = np.empty((n_surf, 1, 1, 1), dtype=np.float32)
        surf_iqr = np.empty((n_surf, 1, 1, 1), dtype=np.float32)
        for i in range(n_surf):
            tile, q10, iqr = pool[int(rng.integers(len(pool)))]
            y0 = int(rng.integers(0, 512 - 96 + 1))
            x0 = int(rng.integers(0, 512 - 96 + 1))
            surf_raw96[i] = tile[:, y0 : y0 + 96, x0 : x0 + 96]
            surf_q10[i, 0, 0, 0] = q10
            surf_iqr[i, 0, 0, 0] = iqr

        t96 = torch.from_numpy(surf_raw96).to(self.device)
        angles = torch.as_tensor(rng.uniform(0.0, 2 * math.pi, size=n_surf), device=self.device, dtype=torch.float32)
        fh = torch.as_tensor(rng.random(n_surf) < 0.5, device=self.device)
        fv = torch.as_tensor(rng.random(n_surf) < 0.5, device=self.device)
        raw_s = rotate_crop_16x64(t96, angles, fh, fv)  # (n_surf, 16, 64, 64)
        cal_s = ((raw_s - torch.from_numpy(surf_q10).to(self.device)) / torch.from_numpy(surf_iqr).to(self.device)).clamp(-3.0, 5.0)

        # B) Sample n_cart randomly oriented 16x64x64 slabs from the 21 unlabeled Cartesian scrolls
        scroll_lists = self.cart_by_scroll[int(valid)]
        raw_c = torch.empty((n_cart, 16, 64, 64), device=self.device, dtype=torch.float32)
        cal_c = torch.empty_like(raw_c)
        for i in range(n_cart):
            sc = scroll_lists[int(rng.integers(len(scroll_lists)))]
            ci = sc[int(rng.integers(len(sc)))]
            vol = self.cart_ct_chunks[ci]  # (Z, Y, X) uint8
            pitch = self.cart_pitches[ci]
            # Random 3D orientation (uniform SO(3) rotation!)
            a = rng.standard_normal(3).astype(np.float32)
            a /= np.linalg.norm(a) + 1e-8
            b = rng.standard_normal(3).astype(np.float32)
            b -= np.dot(b, a) * a
            b /= np.linalg.norm(b) + 1e-8
            rot = torch.from_numpy(np.stack((a, b, np.cross(a, b)), axis=0)).to(self.device)  # (3, 3)
            # Center near middle of chunk with small jitter so slab stays inside chunk
            sh = np.array(vol.shape[::-1], dtype=np.float32)  # (X, Y, Z)
            center = torch.from_numpy(sh / 2.0 + rng.uniform(-8.0, 8.0, size=3).astype(np.float32)).to(self.device)
            xyz = center[None, :] + (self.cart_grid_um @ rot) / pitch
            norm_xyz = 2.0 * xyz / torch.from_numpy(sh - 1.0).to(self.device)[None, :] - 1.0
            grid = norm_xyz.reshape(1, 16, 64, 64, 3)
            v_gpu = torch.from_numpy(vol).to(self.device, dtype=torch.float32)[None, None]
            slab = F.grid_sample(v_gpu, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            raw_c[i] = slab
            cal_c[i] = ((slab - self.cart_q10[ci]) / self.cart_iqr[ci]).clamp(-3.0, 5.0)

        raw = torch.cat((raw_s, raw_c), dim=0)
        cal = torch.cat((cal_s, cal_c), dim=0)
        return raw, cal


def build_inputs_and_targets(raw, cal):
    """Build 2-channel 3D inputs and 3 multi-depth/texture/density targets at 16x16."""
    # Patch-normalized texture channel
    mu = raw.mean((1, 2, 3), keepdim=True)
    sd = raw.std((1, 2, 3), keepdim=True).clamp_min(1.0)
    clean = ((raw - mu) / sd).clamp(-6.0, 6.0)

    # 1) Full 16-plane signed depth profile (avg-pooled 4x to 16x16)
    tgt_depth = F.avg_pool2d(clean, 4)  # (B, 16, 16, 16)

    # 2) Fine texture & signed through-plane asymmetry around center sheet (planes 6..9)
    mid = clean[:, 7:9].mean(1, keepdim=True)  # (B, 1, 64, 64)
    blur = F.avg_pool2d(F.pad(mid, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    high = mid - blur
    dx = F.pad(mid[:, :, :, 1:] - mid[:, :, :, :-1], (0, 1, 0, 0), mode="replicate")
    dy = F.pad(mid[:, :, 1:] - mid[:, :, :-1], (0, 0, 0, 1), mode="replicate")
    grad = (dx.square() + dy.square() + 1e-6).sqrt()
    dz_inner = clean[:, 9:11].mean(1, keepdim=True) - clean[:, 5:7].mean(1, keepdim=True)
    dz_outer = clean[:, 12:15].mean(1, keepdim=True) - clean[:, 1:4].mean(1, keepdim=True)
    tex_stack = torch.cat([mid, high, high.abs(), grad, dz_inner, dz_outer], dim=1)
    tgt_tex = F.avg_pool2d(tex_stack, 4)  # (B, 6, 16, 16)

    # 3) Calibrated density & air-gap profile (preserves absolute attenuation)
    cal_stack = torch.cat(
        [
            cal[:, 6:10].mean(1, keepdim=True),
            cal[:, 10:15].mean(1, keepdim=True) - cal[:, 1:6].mean(1, keepdim=True),
            cal.amin(1, keepdim=True),
            cal.amax(1, keepdim=True),
        ],
        dim=1,
    )
    tgt_cal = F.avg_pool2d(cal_stack, 4)  # (B, 4, 16, 16)

    # Corrupted 2-channel 3D input (noise + block mask applied at token level)
    x = torch.stack((clean + 0.08 * torch.randn_like(clean), cal + 0.04 * torch.randn_like(cal)), dim=1)
    return x, (tgt_depth, tgt_tex, tgt_cal)


def hybrid_loss(net, x, targets, tmask):
    """Hybrid v2.5 loss: 80% masked block prediction + 20% visible-token denoising."""
    grid = net.forward_grid(x, token_mask=tmask)  # (B, width, 16, 16)
    m = tmask.reshape(-1, 1, 16, 16).float()
    v = 1.0 - m
    m_den = m.sum().clamp_min(1.0)
    v_den = v.sum().clamp_min(1.0)
    heads = (net.head_depth, net.head_tex, net.head_cal)
    losses = []
    for head, tgt in zip(heads, targets, strict=True):
        err = F.smooth_l1_loss(head(grid), tgt, beta=0.15, reduction="none")
        l_mask = (err * m).sum() / (m_den * tgt.shape[1])
        l_vis = (err * v).sum() / (v_den * tgt.shape[1])
        losses.append(0.80 * l_mask + 0.20 * l_vis)
    return torch.stack(losses)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    init(args.seed)

    bank = UnlabeledWideBank(device="cuda")
    net = WideDenseViT(width=192, depth=6, heads=6).cuda()
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    warmup = min(600, args.steps // 10)

    def lr_scale(step):
        if step <= warmup:
            return step / max(1, warmup)
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    with torch.no_grad():
        init(981)
        rng_n = np.random.default_rng(981)
        nulls = []
        for _ in range(16):
            raw, cal = bank.sample_batch(args.batch, False, rng_n)
            _, tgts = build_inputs_and_targets(raw, cal)
            nulls.append(torch.stack([F.smooth_l1_loss(torch.zeros_like(t), t, beta=0.15) for t in tgts]))
        null = torch.stack(nulls).mean(0)

        init(73917)
        rng_v = np.random.default_rng(73917)
        valid = []
        for _ in range(12):
            raw, cal = bank.sample_batch(args.batch, True, rng_v)
            vx, vt = build_inputs_and_targets(raw, cal)
            vm = block_mask_16(args.batch, vx.device, ratio=0.45)
            valid.append((vx, vt, vm))

    init(args.seed + 1000)
    rng = np.random.default_rng(args.seed)
    print(f"[WideDenseViT] params={n_params:,} steps={args.steps} batch={args.batch} null={[round(v, 4) for v in null.tolist()]}", flush=True)

    t0 = time.monotonic()
    history = []
    acc = torch.zeros_like(null)
    acc_n = 0
    for step in range(1, args.steps + 1):
        cur_lr = args.lr * lr_scale(step)
        opt.param_groups[0]["lr"] = cur_lr
        raw, cal = bank.sample_batch(args.batch, False, rng)
        x, tgts = build_inputs_and_targets(raw, cal)
        tmask = block_mask_16(args.batch, x.device, ratio=0.45)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            lv = hybrid_loss(net, x, tgts, tmask)
        (lv / null).mean().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        acc += lv.detach()
        acc_n += 1

        if step % 1000 == 0 or step == 400 or step == args.steps:
            with torch.inference_mode():
                val = torch.stack([hybrid_loss(net, vx, vt, vm) for vx, vt, vm in valid]).mean(0).tolist()
            tr = (acc / acc_n).tolist()
            acc.zero_()
            acc_n = 0
            elapsed = time.monotonic() - t0
            history.append({"step": step, "lr": cur_lr, "sec": round(elapsed, 1), "train": tr, "val": val})
            print(f"  step={step:5d}/{args.steps} ({elapsed:5.1f}s) lr={cur_lr:.2e} val={[round(v, 4) for v in val]}", flush=True)
            if step in (args.steps // 2, args.steps):
                tmp = args.out / f"wide_vit_{step}.tmp"
                torch.save(net.state_dict(), tmp)
                tmp.replace(args.out / f"wide_vit_{step}.pt")

    write_json(
        args.out / "pretrain_curve.json",
        {"params": n_params, "steps": args.steps, "batch": args.batch, "null": null.tolist(), "history": history},
    )


if __name__ == "__main__":
    main()
