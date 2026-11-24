"""Front 2: Redesigned CT pretraining (no skip bypass, 60% block masking, z-polarity, anti-aliasing)."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from plane_depth_corpus import Bank as BaseBank
from plane_depth_train import normalize_depth, save
from plane_scale_corpus import OUT as BANK_PATH
from plane_scale_train import model_for, write_json
from plane_ssl import ROOT, equalized, init, relief_target, topology_target

OUT = ROOT / "outputs/foundation/plane_v2"
SIDE = 24
LATERAL_UM = 8.0
DEPTHS_3 = (-19.2, 0.0, 19.2)
DEPTHS_7 = (-28.8, -19.2, -9.6, 0.0, 9.6, 19.2, 28.8)


class PlaneV2Encoder(nn.Module):
    """Transformer-first encoder with 12x12 spatial tokens (16 um stride) and NO raw-stem skip bypass."""

    def __init__(self, in_planes=3, in_channels_per_plane=1, width=128, depth=6, heads=4):
        super().__init__()
        self.in_planes = in_planes
        self.in_channels_per_plane = in_channels_per_plane
        self.width = width
        if in_planes == 3 and in_channels_per_plane == 1:
            # 12x12 tokens directly from 24x24 patch -> every 16 um token passes through all transformer blocks!
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, width, kernel_size=2, stride=2, padding=0),
                nn.GroupNorm(8, width),
            )
            self.is_3d = False
        else:
            # 3D depth-preserving stem: preserves signed through-plane gradients before tokenizing to 12x12
            self.stem3d = nn.Sequential(
                nn.Conv3d(in_channels_per_plane, 24, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=1),
                nn.GroupNorm(6, 24),
                nn.GELU(),
                nn.Conv3d(24, 32, kernel_size=(3, 2, 2), stride=(1, 2, 2), padding=(1, 0, 0)),
                nn.GroupNorm(8, 32),
                nn.GELU(),
            )
            self.proj_z = nn.Sequential(
                nn.Conv2d(32 * in_planes, width, kernel_size=1),
                nn.GroupNorm(8, width),
            )
            self.is_3d = True

        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.mask_token, std=0.02)
        self.position = nn.Parameter(torch.zeros(1, 144, width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(
            *[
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
        # Compact 64-ch spatial feature map (12x12) produced PURELY from transformer output
        self.mix = nn.Sequential(
            nn.Conv2d(width, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        # Pretraining heads (discarded at downstream evaluation)
        self.topo_head = nn.Conv2d(64, 8, 1)
        self.relief_head = nn.Conv2d(64, 8, 1)
        self.zasym_head = nn.Conv2d(64, 4 if in_planes == 3 else 7, 1)

    def tokenize(self, x):
        if self.is_3d:
            # x: (B, C, D, H, W)
            h = self.stem3d(x)  # (B, 32, D, 12, 12)
            b, c, d, hh, ww = h.shape
            h = self.proj_z(h.reshape(b, c * d, hh, ww))  # (B, width, 12, 12)
        else:
            # x: (B, 3, H, W)
            h = self.stem(x)  # (B, width, 12, 12)
        return h.flatten(2).transpose(1, 2)  # (B, 144, width)

    def features(self, x, token_mask=None):
        tok = self.tokenize(x)
        if token_mask is not None:
            # token_mask: (B, 144) bool, True = masked out
            tok = torch.where(token_mask.unsqueeze(-1), self.mask_token, tok)
        tok = self.norm(self.blocks(tok + self.position))
        grid = tok.transpose(1, 2).reshape(-1, self.width, 12, 12)
        return self.mix(grid)


def block_mask(batch_size, device, ratio=0.60):
    """Generate contiguous 2D block masks on the 12x12 token grid (forces non-local context)."""
    mask = torch.zeros(batch_size, 12, 12, dtype=torch.bool, device=device)
    target = int(round(144 * ratio))
    # Place random 3x3 and 4x4 blocks until ~ratio of tokens are masked
    for _ in range(14):
        bh = torch.randint(2, 5, (batch_size,), device=device)
        bw = torch.randint(2, 5, (batch_size,), device=device)
        y0 = (torch.rand(batch_size, device=device) * (12 - bh + 1)).long()
        x0 = (torch.rand(batch_size, device=device) * (12 - bw + 1)).long()
        yy = torch.arange(12, device=device)[None, :, None]
        xx = torch.arange(12, device=device)[None, None, :]
        box = (yy >= y0[:, None, None]) & (yy < (y0 + bh)[:, None, None]) & (
            xx >= x0[:, None, None]
        ) & (xx < (x0 + bw)[:, None, None])
        need = mask.flatten(1).sum(1) < target
        mask = torch.where(need[:, None, None], mask | box, mask)
    return mask.flatten(1)  # (B, 144)


def z_asym_target_3(clean):
    """Equivariant signed through-plane targets for 3-plane stacks (-19.2, 0, +19.2)."""
    lo, mid, hi = clean[:, 0:1], clean[:, 1:2], clean[:, 2:3]
    dz = hi - lo
    up = hi - mid
    dn = mid - lo
    smooth_dz = F.avg_pool2d(F.pad(dz, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
    return torch.cat((dz, up, dn, smooth_dz), dim=1)


def z_asym_target_7(clean, cal):
    """Equivariant signed through-plane + calibrated density targets for 7-plane stacks."""
    # clean: (B, 7, 24, 24) at [-28.8, -19.2, -9.6, 0, +9.6, +19.2, +28.8]
    dz1 = clean[:, 4:5] - clean[:, 2:3]  # +9.6 - -9.6
    dz2 = clean[:, 5:6] - clean[:, 1:2]  # +19.2 - -19.2
    dz3 = clean[:, 6:7] - clean[:, 0:1]  # +28.8 - -28.8
    # Linear slope across all 7 planes
    w = torch.tensor([-3, -2, -1, 0, 1, 2, 3], device=clean.device, dtype=clean.dtype) / 28.0
    slope = (clean * w[None, :, None, None]).sum(1, keepdim=True)
    # Curvature in z (2nd derivative)
    z2 = (clean[:, 4:5] + clean[:, 2:3]) * 0.5 - clean[:, 3:4]
    # Calibrated absolute intensity & upper-lower calibrated step (preserves air vs papyrus!)
    cal_mid = cal[:, 3:4]
    cal_dz = cal[:, 5:6] - cal[:, 1:2]
    return torch.cat((dz1, dz2, dz3, slope, z2, cal_mid, cal_dz), dim=1)


class BankV2(BaseBank):
    """Upgraded sampler: anti-aliased fine scans, interior+gap diversity, mild tilt jitter, scan-anchored scaling."""

    def __init__(self, path=BANK_PATH, device="cuda"):
        super().__init__(path=path, device=device)
        # Precompute per-scroll robust intensity anchors (q10, q90) for calibrated density channel
        # Using a stride sample of each scroll's staged CT chunks
        self.scroll_q10 = torch.empty(len(self.pitches), device=self.device, dtype=torch.float32)
        self.scroll_iqr = torch.empty(len(self.pitches), device=self.device, dtype=torch.float32)
        self.shapes_xyz = torch.empty((len(self.pitches), 3), device=self.device, dtype=torch.float32)
        files = sorted(Path(path).glob("*.npz"))
        offset = 0
        for f in files:
            with np.load(f) as d:
                raw = d["ct"]
                sub = raw[:: max(1, len(raw) // 200000)].astype(np.float32)
                q10, q90 = np.quantile(sub, [0.10, 0.90])
                n_sites = len(d["chunk_ids"])
                shapes = d["shapes"][d["chunk_ids"]]  # (n_sites, 3) in z, y, x
                self.shapes_xyz[offset : offset + n_sites] = torch.from_numpy(
                    shapes[:, ::-1].copy()
                ).to(self.device)
                self.scroll_q10[offset : offset + n_sites] = float(q10)
                self.scroll_iqr[offset : offset + n_sites] = float(max(q90 - q10, 15.0))
                offset += n_sites
        # 3x3 lateral anti-aliasing sub-pixel offsets for fine (<4 um) scans
        sub_ax = torch.tensor([-1.0, 0.0, 1.0], device=self.device) * (LATERAL_UM / 3.0)
        sy, sx = torch.meshgrid(sub_ax, sub_ax, indexing="ij")
        self.aa_offsets = torch.stack((sx, sy), -1).reshape(9, 2)  # (9, 2)
        self.depths3 = torch.tensor(DEPTHS_3, device=self.device)
        self.depths7 = torch.tensor(DEPTHS_7, device=self.device)

    @torch.no_grad()
    def _trilinear(self, xyz, indices):
        # xyz: (n, ..., 3) in chunk-local (x, y, z) voxel coords
        shape = self.shapes_xyz[indices]  # (n, 3)
        # Clamp safely inside chunk bounds
        dims = (1,) * (xyz.ndim - 2)
        hi = (shape - 1.001).reshape(len(indices), *dims, 3)
        xyz = xyz.clamp(min=0.0).minimum(hi)
        lower = xyz.floor().long()
        frac = xyz - lower
        stride = self.strides[indices].reshape(len(indices), *dims, 3)
        starts = self.starts[indices].reshape(len(indices), *dims)
        flat = (lower * stride).sum(-1) + starts
        corners = (self.corners[None] * self.strides[indices][:, None]).sum(-1)  # (n, 8)
        corners = corners.reshape(len(indices), *dims, 8)
        vals = self.ct[flat.unsqueeze(-1) + corners].float()
        w = torch.where(self.corners.bool(), frac.unsqueeze(-2), 1.0 - frac.unsqueeze(-2)).prod(-1)
        return (vals * w).sum(-1)

    @torch.no_grad()
    def sample_v2(self, n, valid, rng, depths_tensor, anti_alias=True, diverse=True):
        options = self.ids[int(valid)]
        scrolls = rng.integers(len(options), size=n)
        picked = [rng.choice(options[i]) for i in scrolls]
        candidates = rng.integers(8, size=n)
        theta = rng.uniform(0.0, 2 * math.pi, size=n)
        sign = rng.choice([-1.0, 1.0], size=n)
        indices = torch.as_tensor(picked, device=self.device)
        choice = torch.as_tensor(candidates, device=self.device)
        angle = torch.as_tensor(theta, dtype=torch.float32, device=self.device)
        flip = torch.as_tensor(sign, dtype=torch.float32, device=self.device)

        pitch = self.pitches[indices]
        center = self.centers[indices, choice].clone()
        normal = F.normalize(self.normals[indices, choice], dim=1) * flip[:, None]

        if diverse:
            # 35% of batch gets spatial jitter (interior + off-sheet/gap exposure)
            jitter_mask = torch.as_tensor(rng.random(n) < 0.35, device=self.device)
            # Shift up to +-35 um along normal and +-25 um laterally
            shift_um = torch.as_tensor(rng.uniform(-35.0, 35.0, size=(n, 3)), dtype=torch.float32, device=self.device)
            shift_vox = shift_um / pitch[:, None]
            shape = self.shapes_xyz[indices]
            margin_vox = (145.0 / pitch)[:, None]
            shifted = (center + shift_vox).clamp(min=margin_vox, max=(shape - margin_vox - 1.0).clamp_min(margin_vox))
            center = torch.where(jitter_mask[:, None], shifted, center)

            # 50% of batch gets mild tilt jitter (up to 18 deg) so encoder handles real mesh-normal errors
            tilt_mask = torch.as_tensor(rng.random(n) < 0.50, device=self.device)
            rand_v = torch.randn(n, 3, device=self.device)
            rand_v = F.normalize(rand_v - (rand_v * normal).sum(1, keepdim=True) * normal, dim=1)
            tilt_rad = torch.as_tensor(rng.uniform(0.0, math.radians(18.0), size=n), dtype=torch.float32, device=self.device)
            tilted = F.normalize(normal * tilt_rad.cos()[:, None] + rand_v * tilt_rad.sin()[:, None], dim=1)
            normal = torch.where(tilt_mask[:, None], tilted, normal)

        basis = F.one_hot(normal.abs().argmin(dim=1), num_classes=3).float()
        u = F.normalize(torch.cross(basis, normal, dim=1), dim=1)
        v = torch.cross(normal, u, dim=1)
        tangent = u * angle.cos()[:, None] + v * angle.sin()[:, None]
        bitangent = torch.cross(normal, tangent, dim=1)
        frame = torch.stack((tangent, bitangent), 1)  # (n, 2, 3)

        depths_vox = depths_tensor[None] / pitch[:, None]  # (n, D)
        fine_mask = (pitch < 4.0) if anti_alias else torch.zeros(n, dtype=torch.bool, device=self.device)

        # Sample coarse scans directly (1 sample/pixel), anti-alias fine scans via 3x3 lateral box average
        n_d = len(depths_tensor)
        out = torch.empty((n, n_d, SIDE, SIDE), dtype=torch.float32, device=self.device)
        for is_fine in (False, True):
            sel = torch.nonzero(fine_mask == is_fine, as_tuple=False).squeeze(1)
            if len(sel) == 0:
                continue
            idx_s = indices[sel]
            p_s = pitch[sel]
            c_s = center[sel]
            n_s = normal[sel]
            f_s = frame[sel]
            d_s = depths_vox[sel]  # (m, D)
            if not is_fine:
                lat = (self.lateral.unsqueeze(0) @ f_s) / p_s[:, None, None]  # (m, 576, 3)
                orig = c_s[:, None] + lat
                xyz = orig[:, None] + (d_s[:, :, None] * n_s[:, None])[:, :, None]  # (m, D, 576, 3)
                out[sel] = self._trilinear(xyz, idx_s).reshape(len(sel), n_d, SIDE, SIDE)
            else:
                # 3x3 box filter in-plane (exact 8 um area averaging for 2.4 um native voxels!)
                acc = torch.zeros((len(sel), n_d, SIDE * SIDE), dtype=torch.float32, device=self.device)
                for aa_i in range(9):
                    lat_um = self.lateral + self.aa_offsets[aa_i]  # (576, 2)
                    lat = (lat_um.unsqueeze(0) @ f_s) / p_s[:, None, None]
                    orig = c_s[:, None] + lat
                    xyz = orig[:, None] + (d_s[:, :, None] * n_s[:, None])[:, :, None]
                    acc += self._trilinear(xyz, idx_s)
                out[sel] = (acc / 9.0).reshape(len(sel), n_d, SIDE, SIDE)

        q10 = self.scroll_q10[indices][:, None, None, None]
        iqr = self.scroll_iqr[indices][:, None, None, None]
        cal = ((out - q10) / iqr).clamp(-3.0, 5.0)
        return out, cal


def make_batch(bank, valid, rng, batch_size, arm):
    if arm == "v1_matched":
        raw, _ = bank.sample_v2(batch_size, valid, rng, bank.depths3, anti_alias=False, diverse=False)
        clean = normalize_depth(raw)
        targets = (topology_target(equalized(raw)), relief_target(clean))
        hidden = torch.rand_like(raw[:, :1]) < 0.15
        x = clean.masked_fill(hidden, 0.0) + 0.15 * torch.randn_like(raw)
        return x, tuple(F.avg_pool2d(t, 2) for t in targets), None

    if arm == "v2_3plane":
        raw, _ = bank.sample_v2(batch_size, valid, rng, bank.depths3, anti_alias=True, diverse=True)
        clean = normalize_depth(raw)
        targets = (
            F.avg_pool2d(topology_target(equalized(raw)), 2),
            F.avg_pool2d(relief_target(clean), 2),
            F.avg_pool2d(z_asym_target_3(clean), 2),
        )
        tmask = block_mask(batch_size, raw.device, ratio=0.60)
        x = clean + 0.08 * torch.randn_like(clean)
        return x, targets, tmask

    if arm == "v2_7plane":
        raw, cal = bank.sample_v2(batch_size, valid, rng, bank.depths7, anti_alias=True, diverse=True)
        # Normalize using center 3 planes (-19.2, 0, +19.2) = indices (1, 3, 5)
        thin = raw[:, (1, 3, 5)]
        mu = thin.mean((1, 2, 3), keepdim=True)
        sd = thin.std((1, 2, 3), keepdim=True).clamp_min(1.0)
        clean = ((raw - mu) / sd).clamp(-6.0, 6.0)
        targets = (
            F.avg_pool2d(topology_target(equalized(thin)), 2),
            F.avg_pool2d(relief_target(clean[:, (1, 3, 5)]), 2),
            F.avg_pool2d(z_asym_target_7(clean, cal), 2),
        )
        tmask = block_mask(batch_size, raw.device, ratio=0.60)
        # 2-channel 3D input: [patch-normalized texture, scan-anchored calibrated intensity]
        x = torch.stack((clean + 0.08 * torch.randn_like(clean), cal + 0.04 * torch.randn_like(cal)), dim=1)
        return x, targets, tmask

    raise ValueError(arm)


def compute_losses(net, x, targets, tmask, arm):
    if arm == "v1_matched":
        f = net.features(x)
        return torch.stack(
            [
                F.smooth_l1_loss(net.head(f), targets[0], beta=0.15),
                F.smooth_l1_loss(net.relief_head(f), targets[1], beta=0.15),
            ]
        )
    f = net.features(x, token_mask=tmask)
    # Score ONLY on masked tokens (MAE-style) so visible tokens cannot be trivially copied!
    m = tmask.reshape(-1, 1, 12, 12).float()
    denom = m.sum().clamp_min(1.0)
    heads = (net.topo_head, net.relief_head, net.zasym_head)
    vals = []
    for head, tgt in zip(heads, targets, strict=True):
        err = F.smooth_l1_loss(head(f), tgt, beta=0.15, reduction="none")
        vals.append((err * m).sum() / (denom * tgt.shape[1]))
    return torch.stack(vals)


def build_arm(arm, seed=31):
    init(seed)
    if arm == "v1_matched":
        return model_for("medium", seed)
    if arm == "v2_3plane":
        return PlaneV2Encoder(in_planes=3, in_channels_per_plane=1, width=128, depth=6, heads=4)
    if arm == "v2_7plane":
        return PlaneV2Encoder(in_planes=7, in_channels_per_plane=2, width=128, depth=6, heads=4)
    raise ValueError(arm)


def train_arm(arm, steps, batch_size, lr, seed, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = BankV2(BANK_PATH, device="cuda")
    net = build_arm(arm, seed).cuda()
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, fused=True)
    warmup = min(1000, steps // 10)

    def lr_scale(step):
        if step <= warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    # Calibrate null losses & fixed validation set
    with torch.no_grad():
        init(981)
        rng_n = np.random.default_rng(981)
        nulls = []
        for _ in range(20):
            _, tgts, _ = make_batch(bank, False, rng_n, batch_size, arm)
            nulls.append(torch.stack([F.smooth_l1_loss(torch.zeros_like(t), t, beta=0.15) for t in tgts]))
        null = torch.stack(nulls).mean(0)

        init(73917)
        rng_v = np.random.default_rng(73917)
        valid = [make_batch(bank, True, rng_v, batch_size, arm) for _ in range(16)]

    init(seed + 1000)
    rng = np.random.default_rng(seed)
    print(f"[{arm}] params={n_params:,} steps={steps} batch={batch_size} lr={lr} null={[round(v, 4) for v in null.tolist()]}", flush=True)

    t0 = time.monotonic()
    history = []
    acc = torch.zeros_like(null)
    acc_n = 0
    for step in range(1, steps + 1):
        cur_lr = lr * lr_scale(step)
        opt.param_groups[0]["lr"] = cur_lr
        x, tgts, tmask = make_batch(bank, False, rng, batch_size, arm)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss_vec = compute_losses(net, x, tgts, tmask, arm)
        (loss_vec / null).mean().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        acc += loss_vec.detach()
        acc_n += 1

        if step % 1000 == 0 or step == steps or step == 400:
            with torch.inference_mode():
                val = torch.stack([compute_losses(net, vx, vt, vm, arm) for vx, vt, vm in valid]).mean(0).tolist()
            tr = (acc / acc_n).tolist()
            acc.zero_()
            acc_n = 0
            elapsed = time.monotonic() - t0
            row = {"step": step, "lr": cur_lr, "sec": round(elapsed, 1), "train": tr, "val": val}
            history.append(row)
            print(
                f"  [{arm}] step={step:5d}/{steps} ({elapsed:5.1f}s) lr={cur_lr:.2e} val={[round(v, 4) for v in val]}",
                flush=True,
            )
            if step in (steps // 2, steps):
                save(out_dir / f"{arm}_{step}.pt", net.state_dict())

    write_json(
        out_dir / f"{arm}_curve.json",
        {"arm": arm, "params": n_params, "steps": steps, "batch": batch_size, "lr": lr, "seed": seed, "null": null.tolist(), "history": history},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=("v1_matched", "v2_3plane", "v2_7plane"), default=["v2_3plane", "v2_7plane"])
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    for arm in args.arms:
        train_arm(arm, args.steps, args.batch, args.lr, args.seed, args.out)


if __name__ == "__main__":
    main()
