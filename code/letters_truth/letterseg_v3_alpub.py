"""LetterSeg v3: Joint HomerComp + Single-Scribe AL-PUB v2 training (drop-in compatible with foldA.pt/foldB.pt).

Key upgrades over LetterSeg v1/v2:
1. Uses BOTH ICDAR2023 HomerComp (real ancient Greek page layouts & text order) AND Kaggle AL-PUB v2
   (613 high-coverage Oxyrhynchus papyrus manuscripts, >=18/24 Greek letters each).
2. Avoids 'ransom-note' artifacts: on AL-PUB-composed pages (50% of training), preserves the exact
   HomerComp Greek letter sequence and page layout while drawing all swapped glyphs from ONE single
   Oxyrhynchus manuscript (consistent scribe/style), strictly split by manuscript ID between train/val.
3. Wider scale augmentation (zoom 0.60..1.40) so a single 1 cm frame handles both small (~2 mm, Scroll 1)
   and large (4.4 mm, PHerc. 1447) Herculaneum hands cleanly.
4. Exact same ResNet-18 U-Net state_dict keys as foldA.pt/foldB.pt -> 100% drop-in replacement.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

LET = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ")


def cb(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class LetterSegV3(nn.Module):
    """Exact state_dict-compatible drop-in replacement for letterseg.LetterSeg."""

    def __init__(self, init_ckpt=None):
        super().__init__()
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Linear(512, 25)
        if init_ckpt is not None and Path(init_ckpt).exists():
            sd = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            if "model" in sd:
                sd = sd["model"]
            m.load_state_dict(sd)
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
        self.last_d2 = d2
        return self.out(d), self.cls(d2), self.ctr(d2)


def gk(sigma, dev):
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def blur(x, sigma):
    if not torch.is_tensor(sigma):
        if sigma < 0.3:
            return x
        k = gk(sigma, x.device)
        r = (len(k) - 1) // 2
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    out = torch.empty_like(x)
    q = torch.round(sigma * 2) / 2
    for s in torch.unique(q):
        m = q == s
        out[m] = blur(x[m], float(s))
    return out


def smooth_noise(b, size, cell, dev):
    lo = torch.randn(b, 1, max(2, size // cell), max(2, size // cell), device=dev)
    n = F.interpolate(lo, size=(size, size), mode="bicubic", align_corners=False)
    n = n - n.mean((2, 3), keepdim=True)
    return n / (n.std((2, 3), keepdim=True) + 1e-6)


def thresh_frac(n, frac):
    b = n.shape[0]
    flat = n.view(b, -1)
    s, _ = flat.sort(dim=1)
    idx = ((1 - frac).clamp(0, 0.9999) * (flat.shape[1] - 1)).long()
    return (n > s.gather(1, idx.view(-1, 1)).view(b, 1, 1, 1)).float()


@torch.autocast("cuda", enabled=False)
def soft_rank(p, m=None):
    b = p.shape[0]
    v = p.reshape(b, -1).float()
    msk = torch.ones_like(v, dtype=torch.bool) if m is None else m.reshape(b, -1)
    vv = torch.where(msk, v, torch.full_like(v, -1e9))
    s, _ = vv.sort(dim=1, descending=True)
    n = msk.sum(1)
    vmin = torch.where(msk, v, torch.full_like(v, 1e9)).min(1).values
    nfloor = ((v > vmin[:, None] + 1e-6) & msk).sum(1)
    k28 = torch.minimum((0.28 * n).long(), nfloor)
    k05 = torch.minimum((0.05 * n).long(), nfloor)
    t28 = s.gather(1, (k28 - 1).clamp(min=0)[:, None])
    t05 = s.gather(1, (k05.clamp(min=1) - 1)[:, None])
    sr = ((v - t28) / (t05 - t28).clamp(min=1e-6)).clamp(0, 1) * (k28 >= 1)[:, None] * msk
    return sr.view_as(p)


def dice_loss(p, t):
    inter = (p * t).sum((1, 2, 3))
    return (1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)).mean()


def pack_alpub_by_manuscript(src_npz, out_npz, min_vote=0.75, min_classes=18):
    """Pack high-confidence AL-PUB v2 glyphs from high-coverage manuscripts at 64x64 uint8."""
    print(f"Packing AL-PUB v2 single-scribe bank from {src_npz}...", flush=True)
    z = np.load(src_npz)
    x_all, y_all, v_all, m_all = z["X"], z["Y"], z["V"], z["M"]
    ok = v_all >= min_vote
    ms = np.unique(m_all[ok])
    keep_ms = []
    for m in ms:
        if len(np.unique(y_all[ok & (m_all == m)])) >= min_classes:
            keep_ms.append(int(m))
    keep_set = set(keep_ms)
    mask = ok & np.isin(m_all, keep_ms)
    idx = np.nonzero(mask)[0]
    # Downsample 128x128 -> 64x64 cleanly via 2x2 area mean
    x128 = x_all[idx]
    x64 = x128.reshape(-1, 64, 2, 64, 2).mean((2, 4)).astype(np.uint8)
    y = y_all[idx].astype(np.int16)
    m = m_all[idx].astype(np.int32)
    # Strict manuscript-level train/val split (every 10th manuscript -> val)
    val_ms = set(keep_ms[::10])
    is_val = np.isin(m, list(val_ms))
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        Xtr=x64[~is_val],
        Ytr=y[~is_val],
        Mtr=m[~is_val],
        Xva=x64[is_val],
        Yva=y[is_val],
        Mva=m[is_val],
    )
    print(
        f"Saved {out_npz}: {len(keep_ms)} manuscripts ({len(keep_ms)-len(val_ms)} tr / {len(val_ms)} va), "
        f"{(~is_val).sum():,} tr / {is_val.sum():,} va glyphs ({Path(out_npz).stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


class SingleScribeAlpubBank:
    """Fast CPU/GPU lookup of single-scribe AL-PUB glyphs grouped by (manuscript, letter_class)."""

    def __init__(self, npz_path, split="tr", seed=0):
        z = np.load(npz_path)
        self.X = z["X" + split]  # (N, 64, 64) uint8
        Y = z["Y" + split]
        M = z["M" + split]
        self.rng = np.random.default_rng(seed)
        self.by_cls = [np.nonzero(Y == c)[0] for c in range(24)]
        self.ms_list = sorted(int(v) for v in np.unique(M))
        # Pre-index dict[ms][cls] -> np.ndarray of glyph indices
        self.by_ms_cls = {}
        for m in self.ms_list:
            mi = np.nonzero(M == m)[0]
            ym = Y[mi]
            d = {}
            for c in np.unique(ym):
                d[int(c)] = mi[ym == c]
            self.by_ms_cls[m] = d

    def compose_page(self, let_row):
        """Render a 320x320 page matching HomerComp's exact Greek letter sequence & layout using ONE Oxyrhynchus scribe!"""
        ms = self.ms_list[int(self.rng.integers(len(self.ms_list)))]
        ms_map = self.by_ms_cls[ms]
        # Start with clean bright papyrus canvas (255 = bare, dark = ink), matching HomerComp polarity
        canvas = np.full((320, 320), 255.0, dtype=np.float32)
        for cx, cy, bw, bh, cls_f in let_row:
            cls = int(round(cls_f))
            if cls < 0 or cls >= 24 or bw <= 1.0 or bh <= 1.0:
                continue
            pool = ms_map.get(cls, self.by_cls[cls])
            gi = int(pool[int(self.rng.integers(len(pool)))])
            g64 = self.X[gi].astype(np.float32)  # dark ink on bright papyrus
            # Extract local stroke darkness above papyrus background (75th pct of glyph crop)
            bg = np.percentile(g64, 75)
            ink = np.clip((bg - g64) / max(bg - np.percentile(g64, 5), 20.0), 0.0, 1.0)
            # Soft radial window so crop edges fade smoothly to 0
            # In alpub_norm128, the letter fills ~2/3 of the crop -> resize crop to ~1.5 * max(bw, bh)
            side = int(np.clip(round(max(bw, bh) * 1.45), 10, 140))
            t_ink = F.interpolate(torch.from_numpy(ink)[None, None], size=(side, side), mode="bilinear", align_corners=False)[0, 0].numpy()
            # Feather outer 15% border
            r = np.linspace(-1.0, 1.0, side, dtype=np.float32)
            wx = np.clip((1.0 - np.abs(r)) / 0.20, 0.0, 1.0)
            t_ink = t_ink * np.outer(wx, wx)

            x0 = int(round(cx - side / 2.0))
            y0 = int(round(cy - side / 2.0))
            sx0, sy0 = max(0, -x0), max(0, -y0)
            dx0, dy0 = max(0, x0), max(0, y0)
            dx1, dy1 = min(320, x0 + side), min(320, y0 + side)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            patch = t_ink[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
            # Darken canvas multiplicatively / min-blend (matches dark ink on bright papyrus)
            canvas[dy0:dy1, dx0:dx1] = np.minimum(canvas[dy0:dy1, dx0:dx1], 255.0 * (1.0 - 0.85 * patch))
        return np.clip(canvas, 0.0, 255.0).astype(np.uint8)


class PagesV3:
    """Joint HomerComp + Single-Scribe AL-PUB v2 GPU page generator with wider zoom (0.60..1.40)."""

    def __init__(self, data_dir, dev, split="tr", alpub_prob=0.5, seed=0):
        self.dev = dev
        self.alpub_prob = alpub_prob
        z = np.load(Path(data_dir) / "pages_bank.npz")
        self.X = torch.from_numpy(z["X" + split]).to(dev)
        self.Lt_np = z["L" + split]
        self.Lt = torch.from_numpy(self.Lt_np).to(dev)
        self.alpub = SingleScribeAlpubBank(Path(data_dir) / "alpub_by_ms.npz", split=split, seed=seed)
        self.rng = np.random.default_rng(seed + 17)

    def U(self, b, a, bb):
        return torch.rand(b, device=self.dev) * (bb - a) + a

    @torch.no_grad()
    def sample(self, b, out=192, L=None, rot=6.0, zoom=(0.60, 1.40), force_alpub=None):
        dev, U = self.dev, self.U
        C = 320
        idx_np = self.rng.integers(0, len(self.X), size=b)
        idx = torch.from_numpy(idx_np).to(dev)
        L = U(b, 0.0, 1.3) if L is None else torch.full((b,), float(L), device=dev)

        g = self.X[idx].float().unsqueeze(1) / 255.0
        # Replace selected batch items with single-scribe AL-PUB v2 renderings of the exact same HomerComp layout!
        ap = self.alpub_prob if force_alpub is None else (1.0 if force_alpub else 0.0)
        if ap > 0.0:
            use_ap = self.rng.random(b) < ap
            if use_ap.any():
                for bi in np.nonzero(use_ap)[0]:
                    page_u8 = self.alpub.compose_page(self.Lt_np[idx_np[bi]])
                    g[bi, 0] = torch.from_numpy(page_u8).to(dev, dtype=torch.float32) / 255.0

        inv = 1.0 - g
        ink = (inv - blur(inv, 11.0)).clamp(min=0)
        let0 = self.Lt[idx]
        val0 = let0[..., 4] >= 0
        ar = torch.arange(C, device=dev, dtype=torch.float32)
        xm = ((ar[None, None] - let0[..., 0:1]).abs() <= let0[..., 2:3] * 0.6 + 2) & val0[..., None]
        ym = ((ar[None, None] - let0[..., 1:2]).abs() <= let0[..., 3:4] * 0.6 + 2) & val0[..., None]
        box = (torch.bmm(ym.float().transpose(1, 2), xm.float()) > 0).float().unsqueeze(1)
        ink = ink * blur(box, 1.5)
        hi = torch.quantile(ink.view(b, -1), 0.995, dim=1).view(-1, 1, 1, 1)
        ink = (ink / (hi + 1e-3)).clamp(0, 1)
        t = U(b, 0.25, 0.50).view(b, 1, 1, 1)
        tau = U(b, 0.03, 0.10).view(b, 1, 1, 1)
        m = torch.sigmoid((ink - t) / tau) * blur(box, 1.5)

        sz = torch.where(val0, torch.maximum(let0[..., 2], let0[..., 3]), torch.full_like(let0[..., 2], float("nan")))
        zl = (88.0 / torch.nanmedian(sz, dim=1).values).clamp(0.75, 3.0)
        th = U(b, -rot, rot) * math.pi / 180.0
        zv = U(b, *zoom)
        k = (out / C) / (zv * zl)
        c, s = torch.cos(th) * k, torch.sin(th) * k
        j = torch.multinomial(val0.float() + 1e-6, 1)[:, 0]
        lx = (let0[torch.arange(b, device=dev), j, 0] + 0.5) / C * 2 - 1
        ly = (let0[torch.arange(b, device=dev), j, 1] + 0.5) / C * 2 - 1
        ox, oy = U(b, -0.5, 0.5), U(b, -0.5, 0.5)
        tx = lx - (c * ox - s * oy)
        ty = ly - (s * ox + c * oy)
        A = torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)
        grid = F.affine_grid(A, (b, 1, out, out), align_corners=False)
        amp = U(b, 0.0, 0.01 + 0.02 * L.clamp(max=1.3)).view(b, 1, 1, 1)
        disp = torch.cat([smooth_noise(b, out, 24, dev), smooth_noise(b, out, 24, dev)], 1).permute(0, 2, 3, 1) * amp
        m = F.grid_sample(m, grid + disp, mode="bilinear", padding_mode="zeros", align_corners=False)

        let = let0.clone()
        xin = (let[..., 0] + 0.5) / C * 2 - 1 - tx[:, None]
        yin = (let[..., 1] + 0.5) / C * 2 - 1 - ty[:, None]
        det = (k * k)[:, None]
        xo = (c[:, None] * xin + s[:, None] * yin) / det
        yo = (-s[:, None] * xin + c[:, None] * yin) / det
        let[..., 0] = ((xo + 1) * out - 1) / 2
        let[..., 1] = ((yo + 1) * out - 1) / 2
        let[..., 2] *= (zv * zl)[:, None]
        let[..., 3] *= (zv * zl)[:, None]
        outside = (let[..., 0] < 0) | (let[..., 0] >= out) | (let[..., 1] < 0) | (let[..., 1] >= out)
        let[..., 4] = torch.where(outside, torch.full_like(let[..., 4], -1), let[..., 4])

        m = torch.sigmoid((blur(m, U(b, 1.5, 4.5)) - U(b, 0.14, 0.30).view(b, 1, 1, 1)) / 0.04)
        clean = m.clamp(0, 1)
        # Degraded variant (half of training uses degraded strokes, matching original LetterSeg)
        holes = thresh_frac(smooth_noise(b, out, 12, dev), U(b, 0, 1) * (0.12 + 0.25 * L))
        deg = blur(clean * (1 - holes * (torch.rand(b, 1, 1, 1, device=dev) < 0.5).float()), 1.0)
        return dict(P=deg, clean=clean, let=let)


class GenV3:
    def __init__(self, data_dir, noise_regs, dev="cuda", split="tr", seed=0):
        self.dev = dev
        self.rng = np.random.default_rng(seed)
        self.pg = PagesV3(data_dir, dev, split=split, alpub_prob=0.5, seed=seed)
        self.N = {}
        for r in noise_regs:
            self.N[r] = torch.from_numpy(np.load(Path(data_dir) / f"P0_{r}.npy").astype(np.float32)).to(dev)
        self.regs = list(noise_regs)

    def noise(self, b):
        out = []
        for _ in range(b):
            r = self.regs[int(self.rng.integers(len(self.regs)))]
            src = self.N[r]
            h, w = src.shape
            y = int(self.rng.integers(0, max(1, h - 1024 + 1)))
            x = int(self.rng.integers(0, max(1, w - 1024 + 1)))
            k = int(self.rng.integers(4))
            fl = bool(self.rng.integers(2))
            t = torch.rot90(src[y : y + 1024, x : x + 1024], k, (0, 1))
            out.append(t.flip(1) if fl else t)
        return F.interpolate(torch.stack(out)[:, None], size=192, mode="area")

    def batch(self, b=32, amp=None, force_alpub=None):
        p = self.pg.sample(b, out=192, rot=6.0, zoom=(0.60, 1.40), force_alpub=force_alpub)
        clean = p["clean"]
        sig = torch.where(torch.rand(b, 1, 1, 1, device=self.dev) < 0.5, clean, p["P"]) if amp is None else clean
        N = self.noise(b)
        if amp is None:
            a = torch.exp(torch.rand(b, 1, 1, 1, device=self.dev) * (math.log(1.5) - math.log(0.08)) + math.log(0.08))
        else:
            a = torch.full((b, 1, 1, 1), float(amp), device=self.dev)
        pm = N + a * blur(sig, torch.rand(b, device=self.dev) + 0.5)
        X = soft_rank(pm).view(b, 1, 192, 192)
        return X, clean, p["let"]


def targets(clean, let, q=4):
    b, _, h0, w0 = clean.shape
    h, w = h0 // q, w0 // q
    ys = (torch.arange(h, device=clean.device) + 0.5) * q
    xs = (torch.arange(w, device=clean.device) + 0.5) * q
    dx = (xs[None, None] - let[..., 0:1]) / (let[..., 2:3] * 0.5 + 1e-3)
    dy = (ys[None, None] - let[..., 1:2]) / (let[..., 3:4] * 0.5 + 1e-3)
    d = torch.maximum(dy.abs()[:, :, :, None], dx.abs()[:, :, None, :])
    real = (let[..., 2] > 1) & (let[..., 0] > -w0) & (let[..., 0] < 2 * w0)
    d = torch.where(real[:, :, None, None], d, torch.full_like(d, 9.0))
    dm, j = d.min(1)
    cls = let[..., 4].long().gather(1, j.view(b, -1)).view(b, h, w)
    ink = F.avg_pool2d(clean, q)[:, 0] > 0.25
    cm = torch.full((b, h, w), 24, dtype=torch.long, device=clean.device)
    inbox = dm <= 1.0
    cm[ink & inbox & (cls >= 0)] = cls[ink & inbox & (cls >= 0)]
    cm[ink & (~inbox | (cls < 0))] = 255
    ok = (let[..., 4] >= 0) & (let[..., 0] >= 0) & (let[..., 0] < w0) & (let[..., 1] >= 0) & (let[..., 1] < h0)
    g = torch.exp(-((ys[None, None, :, None] - let[..., 1, None, None]) ** 2 + (xs[None, None, None, :] - let[..., 0, None, None]) ** 2) / (2 * (2.0 * q) ** 2)) * ok[:, :, None, None]
    return (clean > 0.5).float(), cm, g.max(1, keepdim=True).values


def loss_fn(net, X, clean, let):
    zi, zc, zh = net(X)
    t_ink, cm, g = targets(clean, let)
    wt = torch.ones(25, device=X.device)
    wt[24] = 0.3
    li = F.binary_cross_entropy_with_logits(zi, t_ink) + dice_loss(torch.sigmoid(zi), t_ink)
    lc = F.cross_entropy(zc, cm, weight=wt, ignore_index=255)
    lh = (F.binary_cross_entropy_with_logits(zh, g, reduction="none") * (1 + 9 * g)).mean()
    return li + 1.5 * lc + 2.0 * lh, (float(li), float(lc), float(lh))


@torch.no_grad()
def synth_eval(net, gen, force_alpub, amps=(0.15, 0.3, 0.6, 1.5), nb=6, seed=4242):
    # Deterministic eval stream so convergence curves have low noise
    st_cpu = torch.get_rng_state()
    st_gpu = torch.cuda.get_rng_state()
    torch.manual_seed(seed)
    gen.rng = np.random.default_rng(seed)
    gen.pg.rng = np.random.default_rng(seed + 17)
    gen.pg.alpub.rng = np.random.default_rng(seed + 31)
    out = {}
    for a in amps:
        ok = n = 0
        dc = []
        for _ in range(nb):
            X, clean, let = gen.batch(32, amp=a, force_alpub=force_alpub)
            zi, zc, zh = net(X)
            v = (let[..., 4] >= 0) & (let[..., 0] >= 4) & (let[..., 0] < 188) & (let[..., 1] >= 4) & (let[..., 1] < 188)
            pc = F.softmax(zc, 1)[:, :24]
            bi, li = torch.nonzero(v, as_tuple=True)
            cx = (let[bi, li, 0] / 4).long().clamp(0, 47)
            cy = (let[bi, li, 1] / 4).long().clamp(0, 47)
            pp = F.avg_pool2d(pc, 5, 1, 2)[bi, :, cy, cx].argmax(1)
            ok += int((pp == let[bi, li, 4].long()).sum())
            n += len(bi)
            p = torch.sigmoid(zi) > 0.5
            t = clean > 0.5
            dc.append(float(2 * (p & t).sum() / ((p.sum() + t.sum()).clamp(min=1))))
        out[str(a)] = (round(ok / max(n, 1), 3), round(float(np.mean(dc)), 3))
    torch.set_rng_state(st_cpu)
    torch.cuda.set_rng_state(st_gpu)
    return out


def train_fold(data_dir, out_dir, tag, noise_regs, steps=24000, seed=0):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    init_ckpt = Path(data_dir) / "C_realbg_model.pt"
    net = LetterSegV3(init_ckpt=init_ckpt if init_ckpt.exists() else None).to(dev)
    gen_tr = GenV3(data_dir, noise_regs, dev=dev, split="tr", seed=seed)
    gen_va = GenV3(data_dir, noise_regs, dev=dev, split="va", seed=seed + 1)

    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05)
    t0 = time.monotonic()
    ev_hc = ev_ap = {}
    best_score = -1.0
    best_step = 0
    best_state = None
    history = []
    check_every = 2000 if steps >= 12000 else 1000
    for it in range(1, steps + 1):
        net.train()
        X, clean, let = gen_tr.batch(32)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss, parts = loss_fn(net, X, clean, let)
        loss.backward()
        opt.step()
        sched.step()
        if it % check_every == 0 or it == steps:
            net.eval()
            ev_hc = synth_eval(net, gen_va, force_alpub=False, nb=6, seed=4242)
            ev_ap = synth_eval(net, gen_va, force_alpub=True, nb=6, seed=4243)
            score = float(np.mean([ev_hc[k][0] for k in ("0.3", "0.6", "1.5")] + [ev_ap[k][0] for k in ("0.3", "0.6", "1.5")]))
            if score > best_score:
                best_score, best_step = score, it
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            history.append({"step": it, "sec": round(time.monotonic() - t0, 1), "score": round(score, 4), "hc": ev_hc, "ap": ev_ap})
            print(
                f"[{tag}] step={it:5d}/{steps} ({time.monotonic()-t0:5.0f}s) "
                f"loss=({parts[0]:.3f},{parts[1]:.3f},{parts[2]:.4f}) score={score:.3f} (best={best_score:.3f}@{best_step}) "
                f"| HC={ev_hc} | AP={ev_ap}",
                flush=True,
            )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        net.load_state_dict(best_state)
    torch.save(net.state_dict(), Path(out_dir) / f"{tag}.pt")
    meta = {"tag": tag, "noise": noise_regs, "steps": steps, "best_step": best_step, "best_score": best_score, "history": history}
    (Path(out_dir) / f"{tag}_train.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {Path(out_dir) / f'{tag}.pt'} (best@{best_step}, score={best_score:.3f})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("pack")
    pp.add_argument("--src", default="data/greek_htr/alpub_norm128.npz")
    pp.add_argument("--out", default="outputs/letterseg_v3/alpub_by_ms.npz")

    pt = sub.add_parser("train")
    pt.add_argument("--data-dir", required=True)
    pt.add_argument("--out-dir", required=True)
    pt.add_argument("--steps", type=int, default=8000)
    pt.add_argument("--folds", default="foldA_v3,foldB_v3")
    args = p.parse_args()

    if args.cmd == "pack":
        pack_alpub_by_manuscript(args.src, args.out)
    elif args.cmd == "train":
        fold_cfg = {
            "foldA_v3": (["r3", "r4", "r5", "r6", "r8", "r9"], 0),
            "foldB_v3": (["r1", "r2", "r5", "r7", "r8", "r9"], 1),
            "foldA_v3_long": (["r3", "r4", "r5", "r6", "r8", "r9"], 0),
            "foldB_v3_long": (["r1", "r2", "r5", "r7", "r8", "r9"], 1),
        }
        for f in args.folds.split(","):
            regs, seed = fold_cfg[f.strip()]
            train_fold(args.data_dir, args.out_dir, f.strip(), regs, steps=args.steps, seed=seed)


if __name__ == "__main__":
    main()
