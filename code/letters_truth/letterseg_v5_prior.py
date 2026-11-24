"""LetterSeg v5: Dedicated Hypothesis (2) Noisy-Map Ink Prior & Referee.

Combines the exact winning ingredients identified by our v1 vs v3_long vs v4 ablation:
  - Architecture: ResNet-34 + 2x 2D-RoPE SwiGLU line-context bottleneck (30.65M params) at v1's 192x192 scale
    (6x6 RoPE tokens span the entire 1 cm frame with global ancient Greek line context).
  - Data mix: 85% untouched full-page HomerComp papyrus lines (authentic inter-letter spacing, ligatures,
    and upright left-to-right Greek glyph geometry) + 15% single-scribe AL-PUB v2 (scribe diversity).
  - Noisy-CT degradation regime (targeting zero-shot ResUNet/argus ink maps rather than clean maps):
      * 50% harsh noisy/weak regime: amp log-uniform(0.08, 0.45), wide blur sigma U(0.6, 2.2),
        65% degraded strokes, PLUS synthetic correlated papyrus clutter blobs (simulating donor halo-bias clutter!)
      * 50% moderate-to-good regime: amp log-uniform(0.35, 1.50), blur sigma U(0.5, 1.6), 50% degraded strokes
  - Checkpoint selection explicitly maximizes noisy-map (amp=0.15, 0.30) ink Dice + letter accuracy.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from letterseg_v3_alpub import LET, PagesV3, blur, dice_loss, soft_rank, targets
from letterseg_v4 import LetterSegV4


def add_correlated_clutter(noise_b1hw, rng_dev_prob=0.45):
    """Add smooth correlated non-letter clutter blobs (like zero-shot CT papyrus false positives) to background noise."""
    b, _, h, w = noise_b1hw.shape
    dev = noise_b1hw.device
    apply_m = (torch.rand(b, 1, 1, 1, device=dev) < rng_dev_prob).float()
    # Low-frequency random Gaussian field -> smooth 15-40px blobs at 192px scale
    g1 = torch.randn(b, 1, h // 8, w // 8, device=dev)
    blobs1 = F.interpolate(g1, size=(h, w), mode="bilinear", align_corners=False)
    g2 = torch.randn(b, 1, h // 16, w // 16, device=dev)
    blobs2 = F.interpolate(g2, size=(h, w), mode="bilinear", align_corners=False)
    blobs = F.relu(0.6 * blobs1 + 0.4 * blobs2 - 0.35)
    amp = torch.rand(b, 1, 1, 1, device=dev) * 0.35 + 0.08
    return noise_b1hw + apply_m * amp * blobs


class GenV5:
    def __init__(self, data_dir, noise_regs, dev="cuda", split="tr", out_size=192, seed=0):
        self.dev = dev
        self.out_size = out_size
        self.rng = np.random.default_rng(seed)
        # 85% untouched full-page HomerComp + 15% single-scribe AL-PUB v2
        self.pg = PagesV3(data_dir, dev, split=split, alpub_prob=0.15, seed=seed)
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

    def batch(self, b=32, amp=None, force_source=None):
        fa = None if force_source is None else (force_source == "alpub")
        samp = self.pg.sample(b, out=self.out_size, rot=6.0, zoom=(0.70, 1.30), force_alpub=fa)
        clean = samp["clean"]
        n_bg = self.noise(b)
        if amp is None:
            # 50% harsh noisy/weak regime + 50% moderate-to-good regime
            is_weak = torch.rand(b, 1, 1, 1, device=self.dev) < 0.50
            a_weak = torch.exp(torch.rand(b, 1, 1, 1, device=self.dev) * (math.log(0.45) - math.log(0.08)) + math.log(0.08))
            a_good = torch.exp(torch.rand(b, 1, 1, 1, device=self.dev) * (math.log(1.50) - math.log(0.35)) + math.log(0.35))
            a = torch.where(is_weak, a_weak, a_good)
            # Degraded broken strokes more frequent in noisy regime
            use_deg = torch.rand(b, 1, 1, 1, device=self.dev) < torch.where(is_weak, 0.65, 0.45)
            sig = torch.where(use_deg, samp["P"], clean)
            sig_blur = torch.where(
                is_weak.view(b),
                torch.rand(b, device=self.dev) * 1.6 + 0.6,   # 0.6..2.2 px blobby CT strokes
                torch.rand(b, device=self.dev) * 1.1 + 0.5,   # 0.5..1.6 px cleaner CT strokes
            )
            n_bg = add_correlated_clutter(n_bg, rng_dev_prob=0.45)
        else:
            a = torch.full((b, 1, 1, 1), float(amp), device=self.dev)
            sig = clean
            sig_blur = torch.full((b,), 1.0, device=self.dev)

        pm = n_bg + a * blur(sig, sig_blur)
        # Occasional smooth gain/vignette modulation (CT surface intensity drift)
        if amp is None and self.rng.random() < 0.35:
            drift = F.interpolate(torch.randn(b, 1, 4, 4, device=self.dev) * 0.12, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)
            pm = pm + drift
        x = soft_rank(pm).view(b, 1, self.out_size, self.out_size)
        return x, clean, samp["let"]


def loss_fn(net, x, clean, let):
    zi, zc, zh = net(x)
    t_ink, cm, g = targets(clean, let)
    wt = torch.ones(25, device=x.device)
    wt[24] = 0.30
    li = F.binary_cross_entropy_with_logits(zi, t_ink) + dice_loss(torch.sigmoid(zi), t_ink)
    lc = F.cross_entropy(zc, cm, weight=wt, ignore_index=255)
    lh = (F.binary_cross_entropy_with_logits(zh, g, reduction="none") * (1.0 + 9.0 * g)).mean()
    # Slightly higher weight on ink recovery + center localization (Hypothesis 2 ink prior & referee!)
    return 1.3 * li + lc + 2.2 * lh, (float(li), float(lc), float(lh))


@torch.no_grad()
def eval_synth(net, gen, amps=(0.15, 0.3, 0.6, 1.5), nb=6):
    net.eval()
    out = {}
    for src in ("homercomp", "alpub"):
        res = {}
        for a in amps:
            ok = n = 0
            dcs = []
            for _ in range(nb):
                x, clean, let = gen.batch(24, amp=a, force_source=src)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zi, zc, _ = net(x)
                zi, zc = zi.float(), zc.float()
                w = gen.out_size
                v = (let[..., 4] >= 0) & (let[..., 0] >= 4) & (let[..., 0] < w - 4) & (let[..., 1] >= 4) & (let[..., 1] < w - 4)
                pc = F.softmax(zc, 1)[:, :24]
                bi, li = torch.nonzero(v, as_tuple=True)
                cx = (let[bi, li, 0] / 4).long().clamp(0, w // 4 - 1)
                cy = (let[bi, li, 1] / 4).long().clamp(0, w // 4 - 1)
                pp = F.avg_pool2d(pc, 5, 1, 2)[bi, :, cy, cx].argmax(1)
                ok += int((pp == let[bi, li, 4].long()).sum())
                n += len(bi)
                p = torch.sigmoid(zi) > 0.5
                t = clean > 0.5
                dcs.append(float(2 * (p & t).sum() / ((p.sum() + t.sum()).clamp(min=1))))
            res[str(a)] = (round(ok / max(n, 1), 3), round(float(np.mean(dcs)), 3))
        out[src] = res
    return out


def train_fold(tag, regs, data_dir, out_dir, steps=16000, batch_size=32, lr=3.5e-4, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    gen_tr = GenV5(data_dir, regs, dev=dev, split="tr", out_size=192, seed=seed)
    gen_va = GenV5(data_dir, regs, dev=dev, split="va", out_size=192, seed=seed + 100)
    net = LetterSegV4(pretrained_backbone=True).to(dev)
    n_p = sum(p.numel() for p in net.parameters())
    print(f"[{tag}] LetterSegV5 (ResNet-34 + 2x RoPE-SwiGLU @ 192px, noisy-CT prior, params={n_p/1e6:.2f}M)", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)

    t0 = time.monotonic()
    best_sc = -1.0
    best_state = None
    best_step = 0
    for step in range(1, steps + 1):
        net.train()
        x, clean, let = gen_tr.batch(batch_size)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = loss_fn(net, x, clean, let)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 2000 == 0 or step == steps:
            ev = eval_synth(net, gen_va, nb=6 if step == steps else 4)
            # Prioritize noisy-map ink Dice + letter accuracy on authentic HomerComp pages!
            hc = ev["homercomp"]
            sc = 0.30 * hc["0.15"][1] + 0.25 * hc["0.3"][1] + 0.20 * hc["0.15"][0] + 0.15 * hc["0.3"][0] + 0.10 * hc["0.6"][0]
            if sc > best_sc:
                best_sc = sc
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(
                f"[{tag}] step={step:5d}/{steps} ({time.monotonic()-t0:5.0f}s) "
                f"loss=({parts[0]:.3f},{parts[1]:.3f},{parts[2]:.4f}) noisy_score={sc:.3f} (best={best_sc:.3f}@{best_step}) | "
                f"HC={hc} | AP={ev['alpub']}",
                flush=True,
            )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / f"{tag}.pt")
    (out_dir / f"{tag}_train.json").write_text(json.dumps({"tag": tag, "noise": regs, "steps": steps, "best_step": best_step, "best_noisy_score": best_sc, "last_eval": ev}, indent=2))
    print(f"Saved {out_dir / f'{tag}.pt'} (best@{best_step}, noisy_score={best_sc:.3f})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--folds", default="foldA_v5,foldB_v5")
    args = parser.parse_args()

    fold_map = {
        "foldA_v5": (["r3", "r4", "r5", "r6", "r8", "r9"], 0),
        "foldB_v5": (["r1", "r2", "r5", "r7", "r8", "r9"], 1),
    }
    for f in [x.strip() for x in args.folds.split(",") if x.strip()]:
        regs, sd = fold_map[f]
        train_fold(f, regs, args.data_dir, args.out_dir, steps=args.steps, batch_size=args.batch, seed=sd)


if __name__ == "__main__":
    main()
