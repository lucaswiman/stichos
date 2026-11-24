"""LetterSeg v4: ResNet-34 + 2D-RoPE SwiGLU Bottleneck Attention + 256x256 Working Resolution + Wider 128-ch OCR Head.

Trains jointly on untouched ICDAR2023 HomerComp pages (50%) + single-scribe AL-PUB v2 pages on HomerComp layouts (50%),
preserving authentic ancient Greek letter order and single-scribe consistency while giving the bottleneck global
line-level self-attention across neighboring letters.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# Reuse single-scribe AL-PUB + HomerComp generator & utilities from letterseg_v3_alpub
sys.path.insert(0, str(Path(__file__).resolve().parent))
from letterseg_v3_alpub import LET, PagesV3, blur, cb, dice_loss, soft_rank, targets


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
        a, b_gate = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * b_gate)


class LetterSegV4(nn.Module):
    """ResNet-34 U-Net + 2x 2D-RoPE SwiGLU line-context bottleneck + wider 128-ch OCR head at 256x256."""

    def __init__(self, pretrained_backbone=True):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.DEFAULT if pretrained_backbone else None
        m = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)
        self.pool = m.maxpool
        self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4

        # Global 2D-RoPE self-attention across the 8x8 bottleneck tokens (entire 1 cm page line context!)
        self.bot_blocks = nn.ModuleList([RoPESwiGLUBlock(512, heads=8, drop=0.1) for _ in range(2)])
        self.bot_norm = nn.LayerNorm(512)

        # Wider decoder + wider 24-class OCR head
        self.d4 = cb(512 + 256, 256)
        self.d3 = cb(256 + 128, 160)
        self.d2 = cb(160 + 64, 128)
        self.d1 = cb(128 + 64, 64)
        self.d0 = cb(64 + 1, 32)
        self.out = nn.Conv2d(32, 1, 1)
        self.cls = nn.Sequential(cb(128, 128), cb(128, 128), nn.Conv2d(128, 25, 1))
        self.ctr = nn.Sequential(cb(128, 64), nn.Conv2d(64, 1, 1))

    def forward(self, sx):
        x = (sx.repeat(1, 3, 1, 1) - 0.45) / 0.25
        st = self.stem(x)
        e1 = self.l1(self.pool(st))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)

        b, c, bh, bw = e4.shape
        tok = e4.flatten(2).transpose(1, 2)
        for blk in self.bot_blocks:
            tok = blk(tok, bh, bw)
        e4 = self.bot_norm(tok).transpose(1, 2).reshape(b, c, bh, bw)

        up = lambda a, bb: torch.cat([F.interpolate(a, size=bb.shape[-2:], mode="bilinear", align_corners=False), bb], 1)
        d = self.d4(up(e4, e3))
        d = self.d3(up(d, e2))
        d2 = self.d2(up(d, e1))
        d = self.d1(up(d2, st))
        d = self.d0(up(d, sx))
        self.last_d2 = d2
        return self.out(d), self.cls(d2), self.ctr(d2)


class GenV4:
    def __init__(self, data_dir, noise_regs, dev="cuda", split="tr", out_size=256, seed=0):
        self.dev = dev
        self.out_size = out_size
        self.rng = np.random.default_rng(seed)
        self.pg = PagesV3(data_dir, dev, split=split, alpub_prob=0.5, seed=seed)
        self.N = {r: torch.from_numpy(np.load(Path(data_dir) / f"P0_{r}.npy").astype(np.float32)).to(dev) for r in noise_regs}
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
        return F.interpolate(torch.stack(out)[:, None], size=self.out_size, mode="area")

    def batch(self, b=24, amp=None, force_alpub=None):
        p = self.pg.sample(b, out=self.out_size, rot=6.0, zoom=(0.60, 1.40), force_alpub=force_alpub)
        clean = p["clean"]
        sig = torch.where(torch.rand(b, 1, 1, 1, device=self.dev) < 0.5, clean, p["P"]) if amp is None else clean
        N = self.noise(b)
        if amp is None:
            a = torch.exp(torch.rand(b, 1, 1, 1, device=self.dev) * (math.log(1.5) - math.log(0.08)) + math.log(0.08))
        else:
            a = torch.full((b, 1, 1, 1), float(amp), device=self.dev)
        pm = N + a * blur(sig, torch.rand(b, device=self.dev) + 0.5)
        X = soft_rank(pm).view(b, 1, self.out_size, self.out_size)
        return X, clean, p["let"]


def loss_fn_v4(net, X, clean, let):
    zi, zc, zh = net(X)
    t_ink, cm, g = targets(clean, let, q=4)
    wt = torch.ones(25, device=X.device)
    wt[24] = 0.3
    li = F.binary_cross_entropy_with_logits(zi, t_ink) + dice_loss(torch.sigmoid(zi), t_ink)
    lc = F.cross_entropy(zc, cm, weight=wt, ignore_index=255)
    lh = (F.binary_cross_entropy_with_logits(zh, g, reduction="none") * (1 + 9 * g)).mean()
    return li + 1.5 * lc + 2.0 * lh, (float(li), float(lc), float(lh))


@torch.no_grad()
def synth_eval_v4(net, gen, force_alpub, amps=(0.15, 0.3, 0.6, 1.5), nb=6, seed=4242):
    st_cpu, st_gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(seed)
    gen.rng = np.random.default_rng(seed)
    gen.pg.rng = np.random.default_rng(seed + 17)
    gen.pg.alpub.rng = np.random.default_rng(seed + 31)
    S = gen.out_size
    g_sz = S // 4
    out = {}
    for a in amps:
        ok = n = 0
        dc = []
        for _ in range(nb):
            X, clean, let = gen.batch(24, amp=a, force_alpub=force_alpub)
            with torch.autocast("cuda", torch.bfloat16):
                zi, zc, zh = net(X)
            v = (let[..., 4] >= 0) & (let[..., 0] >= 6) & (let[..., 0] < S - 6) & (let[..., 1] >= 6) & (let[..., 1] < S - 6)
            pc = F.softmax(zc.float(), 1)[:, :24]
            bi, li = torch.nonzero(v, as_tuple=True)
            cx = (let[bi, li, 0] / 4).long().clamp(0, g_sz - 1)
            cy = (let[bi, li, 1] / 4).long().clamp(0, g_sz - 1)
            pp = F.avg_pool2d(pc, 5, 1, 2)[bi, :, cy, cx].argmax(1)
            ok += int((pp == let[bi, li, 4].long()).sum())
            n += len(bi)
            p = torch.sigmoid(zi.float()) > 0.5
            t = clean > 0.5
            dc.append(float(2 * (p & t).sum() / ((p.sum() + t.sum()).clamp(min=1))))
        out[str(a)] = (round(ok / max(n, 1), 3), round(float(np.mean(dc)), 3))
    torch.set_rng_state(st_cpu)
    torch.cuda.set_rng_state(st_gpu)
    return out


def train_fold_v4(data_dir, out_dir, tag, noise_regs, steps=24000, batch_size=24, seed=0):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"

    net = LetterSegV4(pretrained_backbone=True).to(dev)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[{tag}] LetterSegV4 params={n_params/1e6:.2f}M (ResNet-34 + 2x RoPE-SwiGLU + 256x256)", flush=True)

    gen_tr = GenV4(data_dir, noise_regs, dev=dev, split="tr", out_size=256, seed=seed)
    gen_va = GenV4(data_dir, noise_regs, dev=dev, split="va", out_size=256, seed=seed + 1)

    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=steps, pct_start=0.05)

    t0 = time.monotonic()
    best_score, best_step, best_state = -1.0, 0, None
    history = []
    for it in range(1, steps + 1):
        net.train()
        X, clean, let = gen_tr.batch(batch_size)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss, parts = loss_fn_v4(net, X, clean, let)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        if it % 2000 == 0 or it == steps:
            net.eval()
            ev_hc = synth_eval_v4(net, gen_va, force_alpub=False, nb=6, seed=4242)
            ev_ap = synth_eval_v4(net, gen_va, force_alpub=True, nb=6, seed=4243)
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
    meta = {"tag": tag, "arch": "LetterSegV4_resnet34_rope_256", "params": n_params, "noise": noise_regs, "steps": steps, "best_step": best_step, "best_score": best_score, "history": history}
    (Path(out_dir) / f"{tag}_train.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {Path(out_dir) / f'{tag}.pt'} (best@{best_step}, score={best_score:.3f})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--folds", default="foldA_v4,foldB_v4")
    args = p.parse_args()

    fold_cfg = {
        "foldA_v4": (["r3", "r4", "r5", "r6", "r8", "r9"], 0),
        "foldB_v4": (["r1", "r2", "r5", "r7", "r8", "r9"], 1),
    }
    for f in args.folds.split(","):
        regs, seed = fold_cfg[f.strip()]
        train_fold_v4(args.data_dir, args.out_dir, f.strip(), regs, steps=args.steps, batch_size=args.batch, seed=seed)


if __name__ == "__main__":
    main()
