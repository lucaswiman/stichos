"""Fast compiled 256x256 Multi-Scroll Dense SFT for ResUNetHybridLooped on GB10 / L40S.

Adapts our 16-scroll 256x256 transductive SSL encoder (`ssl16_looped256_s0_step20000.pt`) — or
a matched 256x256 random-init scratch baseline — using:
  - 80% 6-scroll dense native labels (`domenicor046/reader-v2-labels`, 6 scrolls: 0009B, 0139,
    0172, 0343P, 0500P2, 0814; dense bare+ink supervision; 1 held-out val segment per scroll)
  - 20% human-annotated Studio training tiles (`PHerc0814 + PHerc0009B`, exact rng=42 90/10 split
    keeping `donor_va` strictly untouched) for crisp human letter edges.
  - ZERO labels from held-out evaluation scrolls (`PHerc0841`, `PHerc1447`, `PHerc1451`).

Uses Triton `exact_384` MAD, `BF16GroupNorm`, `torch.compile(mode="default")`, multi-worker
`PinnedBatchPrefetcher`, and sync-free central-192 hard-negative BCE + Dice loss (`[32:224]`).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    _ps = str(ROOT / _p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from fast_ct_ops import (
    PinnedBatchPrefetcher,
    augment_sft_batch_fast,
    configure_cuda_fast_defaults,
    enable_bf16_groupnorm,
    foreach_ema_update,
)
from resunet_variants import ResUNetHybridLooped

FORBIDDEN = {"0841", "1447", "1451", "PHerc0841", "PHerc1447", "PHerc1451"}
TRAIN_SCROLLS = ("PHerc0814", "PHerc0009B")


def _init_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def central192_hardneg_bce_dice_fast(logits: torch.Tensor, labels: torch.Tensor, margin: int = 32) -> torch.Tensor:
    """Sync-free central-192 ([32:224, 32:224]) hard-negative BCE + soft Dice for 256x256 crops."""
    h, w = logits.shape[-2], logits.shape[-1]
    lg = logits[:, margin : h - margin, margin : w - margin].float()
    lb = labels[:, margin : h - margin, margin : w - margin]
    sup_f = (lb > 0).float()
    y = (lb == 2).float()

    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
    p = torch.sigmoid(lg)
    p_det = p.detach()
    w_px = torch.where(y > 0.5, 2.0, 1.0 + 2.0 * p_det * p_det)
    w_sup = w_px * sup_f
    l_bce = (bce * w_sup).sum() / w_sup.sum().clamp_min(1.0)

    pr = p * sup_f
    yt = y * sup_f
    inter = (pr * yt).sum(dim=(1, 2))
    denom = pr.sum(dim=(1, 2)) + yt.sum(dim=(1, 2))
    l_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return l_bce + 0.5 * l_dice


class MultiScrollDense256Bank:
    """Balanced 6-scroll dense reader-v2 pack + optional human Studio donor tiles (zero held-out leakage)."""

    def __init__(
        self,
        dense_pack_dir: Path,
        studio_frac: float = 0.20,
        donor_pack: Path | None = None,
        block_share_frac: float = 1.0,
        block_share_seed: int = 0,
    ):
        self.studio_frac = float(studio_frac)
        self.dense_tr_scrolls: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        self.dense_va_items: list[tuple[np.ndarray, np.ndarray]] = []

        rng_bs = np.random.default_rng(block_share_seed + 777)
        for mt_fp in sorted(dense_pack_dir.glob("meta_*.json")):
            meta = json.loads(mt_fp.read_text())
            obj = meta["object"]
            assert obj not in FORBIDDEN and meta.get("scroll", "") not in FORBIDDEN, f"LEAKAGE BLOCKED: {obj}"
            cts = np.load(dense_pack_dir / f"cts_{obj}.npy", mmap_mode="r")
            mks = np.load(dense_pack_dir / f"masks_{obj}.npy", mmap_mode="r")
            tr_idx = [i for i, it in enumerate(meta["items"]) if not it.get("is_val_seg", False)]
            va_idx = [i for i, it in enumerate(meta["items"]) if it.get("is_val_seg", False)]
            if block_share_frac < 0.999 and len(tr_idx) > 8:
                keep_n = max(8, int(round(len(tr_idx) * block_share_frac)))
                tr_idx = list(rng_bs.choice(tr_idx, size=keep_n, replace=False))
            self.dense_tr_scrolls.append((obj, cts, mks, np.asarray(tr_idx, dtype=np.int32)))
            for i in va_idx[:32]:
                self.dense_va_items.append((cts[i], mks[i]))

        assert self.dense_tr_scrolls, f"No dense shards found in {dense_pack_dir}"
        n_tr_dense = sum(len(x[3]) for x in self.dense_tr_scrolls)
        print(
            f"Loaded 6-scroll dense pack ({len(self.dense_tr_scrolls)} scrolls): "
            f"{n_tr_dense} train slabs, {len(self.dense_va_items)} segment-disjoint val slabs",
            flush=True,
        )

        # Optional human-annotated Studio training tiles (PHerc0814 + PHerc0009B, exact rng=42 90/10 split)
        self.studio_tr: list[dict] = []
        self.studio_va: list[dict] = []
        if self.studio_frac > 0.0:
            if donor_pack is not None:
                dp = Path(donor_pack)
                cts = np.load(dp / "cts.npy", mmap_mode="r")
                msks = np.load(dp / "masks.npy", mmap_mode="r")
                meta = json.loads((dp / "meta.json").read_text())
                items = [{"ct": cts[i], "mask": msks[i], "scroll": m["scroll"], "is_bare": bool(m["is_bare"])} for i, m in enumerate(meta)]
            else:
                from resunet_384_wholeletter import load_all_donor_tiles_with_bare
                items = load_all_donor_tiles_with_bare(TRAIN_SCROLLS)
            rng_sp = np.random.default_rng(42)
            idx = np.arange(len(items))
            rng_sp.shuffle(idx)
            nv = max(1, int(round(len(items) * 0.10)))
            self.studio_va = [items[i] for i in idx[:nv]]
            self.studio_tr = [items[i] for i in idx[nv:]]
            if block_share_frac < 0.999:
                keep_s = max(64, int(round(len(self.studio_tr) * block_share_frac)))
                sel_s = rng_bs.choice(len(self.studio_tr), size=keep_s, replace=False)
                self.studio_tr = [self.studio_tr[i] for i in sel_s]
            print(
                f"Loaded Studio human donor bank (studio_frac={self.studio_frac:.0%}): "
                f"{len(self.studio_tr)} train tiles, {len(self.studio_va)} held-out val tiles",
                flush=True,
            )

    def fill_train_batch(self, bufs: list[np.ndarray], rng: np.random.Generator) -> None:
        raw_out, lab_out = bufs[0], bufs[1]  # (B, 16, 320, 320), (B, 320, 320) uint8
        b, d_out, h_out, w_out = raw_out.shape
        n_sc = len(self.dense_tr_scrolls)
        for i in range(b):
            if self.studio_tr and float(rng.random()) < self.studio_frac:
                it = self.studio_tr[int(rng.integers(0, len(self.studio_tr)))]
                ct, msk = it["ct"], it["mask"]  # (16, 512, 512), (512, 512)
                th, tw = msk.shape
                y0 = int(rng.integers(0, th - h_out + 1))
                x0 = int(rng.integers(0, tw - w_out + 1))
                raw_out[i] = ct[:, y0 : y0 + h_out, x0 : x0 + w_out]
                lab_out[i] = msk[y0 : y0 + h_out, x0 : x0 + w_out]
            else:
                _, cts, mks, tr_idx = self.dense_tr_scrolls[int(rng.integers(0, n_sc))]
                k = int(tr_idx[int(rng.integers(0, len(tr_idx)))])
                ct = cts[k]  # (22, 320, 320)
                d = ct.shape[0]
                # True zero-clamp +-3 depth jitter inside 22 z-planes!
                z0 = int(rng.integers(0, d - d_out + 1)) if d > d_out else 0
                raw_out[i] = ct[z0 : z0 + d_out]
                lab_out[i] = mks[k]

    def sample_val_batch(self, items: list, batch_size: int, is_studio: bool, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        raw = np.empty((batch_size, 16, 320, 320), dtype=np.uint8)
        lab = np.empty((batch_size, 320, 320), dtype=np.uint8)
        for i in range(batch_size):
            if is_studio:
                it = items[int(rng.integers(0, len(items)))]
                ct, msk = it["ct"], it["mask"]
                y0 = (msk.shape[0] - 320) // 2
                x0 = (msk.shape[1] - 320) // 2
                raw[i] = ct[:, y0 : y0 + 320, x0 : x0 + 320]
                lab[i] = msk[y0 : y0 + 320, x0 : x0 + 320]
            else:
                ct, msk = items[int(rng.integers(0, len(items)))]
                z0 = max(0, (ct.shape[0] - 16) // 2)
                raw[i] = ct[z0 : z0 + 16]
                lab[i] = msk
        return raw, lab


@torch.no_grad()
def eval_val_loss(model_eval, bank: MultiScrollDense256Bank, batch_size: int, device: str, use_triton: bool) -> dict:
    model_eval.eval()
    out = {}
    for name, items, is_st in (("dense_val", bank.dense_va_items, False), ("studio_val", bank.studio_va, True)):
        if not items:
            continue
        rng_v = np.random.default_rng(999)
        tot = 0.0
        n_batches = 6
        for _ in range(n_batches):
            raw_np, lab_np = bank.sample_val_batch(items, batch_size, is_studio=is_st, rng=rng_v)
            raw_u8 = torch.from_numpy(raw_np).to(device, non_blocking=True)
            lab_u8 = torch.from_numpy(lab_np).to(device, non_blocking=True)
            x, y = augment_sft_batch_fast(
                raw_u8, lab_u8, augment=False, depth_jitter=0, slice_drop_prob=0.0,
                mad_mode="exact_384", use_triton=use_triton, out_size=256,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model_eval(x)
            tot += float(central192_hardneg_bce_dice_fast(lg, y).item())
        out[name] = round(tot / n_batches, 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dense-pack", default=str(ROOT / "data/reader_v2_256_pack"))
    ap.add_argument("--donor-pack", default=None, help="Optional pre-packed Studio donor mmap dir (for mcr.local)")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/foundation/sft_256_multiscroll"))
    ap.add_argument("--enc-ckpt", default=None, help="Optional pretrained 256px SSL encoder checkpoint")
    ap.add_argument("--studio-frac", type=float, default=0.20, help="Fraction of human Studio 0814+0009B tiles mixed in")
    ap.add_argument("--block-share-frac", type=float, default=1.0, help="<1.0 for argus-style bagged soup members")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--enc-lr-mult", type=float, default=0.4)
    ap.add_argument("--depth-jitter", type=int, default=2, help="Extra GPU z-jitter (on top of +-3 true z-window on dense slabs)")
    ap.add_argument("--n-loops", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--compile", dest="compile_model", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile_model", action="store_false")
    ap.add_argument("--use-triton", dest="use_triton", action="store_true", default=True)
    ap.add_argument("--no-triton", dest="use_triton", action="store_false")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_final = out_dir / f"{args.tag}_s{args.seed}_ema.pt"
    if ckpt_final.exists():
        print(f"Checkpoint already exists: {ckpt_final}", flush=True)
        return

    configure_cuda_fast_defaults()
    _init_seed(args.seed + 100)
    device = "cuda"

    bank = MultiScrollDense256Bank(
        Path(args.dense_pack),
        studio_frac=args.studio_frac,
        donor_pack=Path(args.donor_pack) if args.donor_pack else None,
        block_share_frac=args.block_share_frac,
        block_share_seed=args.seed,
    )

    arch_kw = {"ch": (24, 48, 96, 192), "bot_w": 320, "n_loops": args.n_loops, "cell_layers": 1, "fast_stem": True}
    model = ResUNetHybridLooped(**arch_kw).to(device)
    if args.enc_ckpt is not None:
        sd = torch.load(args.enc_ckpt, map_location="cpu", weights_only=True)
        enc_sd = sd["enc"] if isinstance(sd, dict) and "enc" in sd else sd
        enc_sd = {k.replace("_orig_mod.", ""): v for k, v in enc_sd.items()}
        missing, unexpected = model.encoder.load_state_dict(enc_sd, strict=True)
        print(f"  Loaded pretrained 256px encoder from {args.enc_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    enable_bf16_groupnorm(model)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    if args.enc_ckpt is not None:
        pg = [
            {"params": list(model.encoder.parameters()), "lr": args.lr * args.enc_lr_mult},
            {"params": list(model.decoder.parameters()), "lr": args.lr},
        ]
        max_lrs = [args.lr * args.enc_lr_mult, args.lr]
    else:
        pg = [{"params": list(model.parameters()), "lr": args.lr}]
        max_lrs = [args.lr]

    opt = torch.optim.AdamW(pg, lr=args.lr, weight_decay=0.04, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lrs, total_steps=args.steps, pct_start=0.08, final_div_factor=25.0
    )
    accum = max(1, args.batch // args.micro_batch)
    assert args.batch == args.micro_batch * accum

    model_fwd = torch.compile(model, mode="default") if args.compile_model else model
    ema_fwd = torch.compile(ema, mode="default") if args.compile_model else ema
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"\n=== 256px Multi-Scroll Dense SFT [{args.tag} | ResUNetHybridLooped ({n_params/1e6:.2f}M) | "
        f"seed={args.seed} | steps={args.steps} | batch={args.batch} ({args.micro_batch}x{accum}) | "
        f"studio={args.studio_frac:.0%} | enc_ckpt={'YES' if args.enc_ckpt else 'SCRATCH'} | "
        f"compile={args.compile_model} triton={args.use_triton}] ===",
        flush=True,
    )

    specs = [((args.micro_batch, 16, 320, 320), torch.uint8), ((args.micro_batch, 320, 320), torch.uint8)]
    t0 = time.monotonic()
    t_win = t0
    t_data_acc = 0.0
    n_log = 0
    loss_acc = torch.zeros((), device=device)
    logs = []
    model.train()

    with PinnedBatchPrefetcher(specs, bank.fill_train_batch, device=device, seed=args.seed + 55000, num_slots=4, num_workers=3) as pf:
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                td0 = time.monotonic()
                raw_u8, lab_u8 = pf.next_batch()
                t_data_acc += time.monotonic() - td0
                x, y = augment_sft_batch_fast(
                    raw_u8, lab_u8, augment=True, depth_jitter=args.depth_jitter,
                    slice_drop_prob=0.15, mad_mode="exact_384", use_triton=args.use_triton, out_size=256,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model_fwd(x)
                loss = central192_hardneg_bce_dice_fast(lg, y)
                (loss / accum).backward()
                loss_acc += loss.detach() / accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            foreach_ema_update(ema, model, decay=0.996, copy_buffers=True)
            n_log += 1

            if step % args.log_every == 0 or step == args.steps:
                torch.cuda.synchronize()
                now = time.monotonic()
                dt_win = max(now - t_win, 1e-6)
                step_ms = 1000.0 * dt_win / n_log
                data_ms = 1000.0 * t_data_acc / n_log
                crops_s = (args.batch * n_log) / dt_win
                eta_m = ((args.steps - step) * (step_ms / 1000.0)) / 60.0
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                lv = float(loss_acc.item() / n_log)
                val_d = eval_val_loss(ema_fwd, bank, args.micro_batch, device, args.use_triton) if (step % 500 == 0 or step == args.steps) else {}
                model.train()
                vstr = " ".join(f"{k}={v:.4f}" for k, v in val_d.items())
                print(
                    f"  [SFT256 {args.tag} s{args.seed}] step={step:5d}/{args.steps} sup={lv:.4f} {vstr} | "
                    f"data={data_ms:4.1f}ms step={step_ms:5.0f}ms ({crops_s:5.1f} crops/s, VRAM={vram_gb:4.1f}GB) ETA={eta_m:.1f}m",
                    flush=True,
                )
                logs.append({"step": step, "sup": round(lv, 4), **val_d, "data_ms": round(data_ms, 2), "step_ms": round(step_ms, 2), "crops_s": round(crops_s, 2)})
                t_win = time.monotonic()
                t_data_acc = 0.0
                n_log = 0
                loss_acc.zero_()

            if step == 5000 and args.steps > 5000:
                ck5 = out_dir / f"{args.tag}_s{args.seed}_step5000_ema.pt"
                torch.save({"state_dict": ema.state_dict(), "arch_cls": "ResUNetHybridLooped", "arch_kwargs": arch_kw, "crop_size": 256, "step": step}, ck5)
                print(f"  Saved intermediate checkpoint: {ck5}", flush=True)

    torch.save(
        {
            "state_dict": ema.state_dict(),
            "arch_cls": "ResUNetHybridLooped",
            "arch_kwargs": arch_kw,
            "crop_size": 256,
            "steps": args.steps,
            "seed": args.seed,
            "enc_ckpt": str(args.enc_ckpt) if args.enc_ckpt else None,
            "studio_frac": args.studio_frac,
            "block_share_frac": args.block_share_frac,
        },
        ckpt_final,
    )
    (out_dir / f"{args.tag}_s{args.seed}_log.json").write_text(
        json.dumps({"tag": args.tag, "seed": args.seed, "steps": args.steps, "elapsed_s": round(time.monotonic() - t0, 1), "logs": logs}, indent=2)
    )
    print(f"=== FINISHED {args.tag} s{args.seed} in {(time.monotonic()-t0)/60:.1f} min -> {ckpt_final} ===", flush=True)


if __name__ == "__main__":
    main()
