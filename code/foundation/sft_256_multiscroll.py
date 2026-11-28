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

from bootstrap_ci import _hist_ap_from_counts
from fast_ct_ops import (
    PinnedBatchPrefetcher,
    augment_sft_batch_fast,
    configure_cuda_fast_defaults,
    enable_bf16_groupnorm,
    foreach_ema_update,
)
from resunet_hybrid_arch import enable_yarn_2d
from resunet_variants import ResUNetHybridDeep, ResUNetHybridLooped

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


def central192_bce_dice_calibrated(logits: torch.Tensor, labels: torch.Tensor, margin: int = 32) -> torch.Tensor:
    """Calibrated unweighted central-192 BCE (w_pos=1.0, proper scoring rule) + 0.5 * batch-level Dice.

    Avoids the 2.0x ink-prior inflation on bare papyrus and avoids empty-crop Dice gradient spikes
    on pure-bare slabs by aggregating Dice intersection/denominator across the full micro-batch.
    """
    h, w = logits.shape[-2], logits.shape[-1]
    lg = logits[:, margin : h - margin, margin : w - margin].float()
    lb = labels[:, margin : h - margin, margin : w - margin]
    sup_f = (lb > 0).float()
    y = (lb == 2).float()

    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
    l_bce = (bce * sup_f).sum() / sup_f.sum().clamp_min(1.0)

    p = torch.sigmoid(lg) * sup_f
    yt = y * sup_f
    inter = (p * yt).sum()
    denom = p.sum() + yt.sum()
    l_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return l_bce + 0.5 * l_dice


def central192_cal_hardneg_bce_dice(logits: torch.Tensor, labels: torch.Tensor, margin: int = 32) -> torch.Tensor:
    """Calibrated sharp-edge hard-negative BCE (w_pos=1.25, w_neg=1+3p^2) + 0.5 * batch-level Dice.

    Preserves ink recall (unlike pure unweighted BCE) while suppressing warm bare-papyrus halos
    and papyrus-crack false positives much more aggressively than w_pos=2.0 hardneg.
    """
    h, w = logits.shape[-2], logits.shape[-1]
    lg = logits[:, margin : h - margin, margin : w - margin].float()
    lb = labels[:, margin : h - margin, margin : w - margin]
    sup_f = (lb > 0).float()
    y = (lb == 2).float()

    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
    p = torch.sigmoid(lg)
    p_det = p.detach()
    w_px = torch.where(y > 0.5, 1.25, 1.0 + 3.0 * p_det * p_det)
    w_sup = w_px * sup_f
    l_bce = (bce * w_sup).sum() / w_sup.sum().clamp_min(1.0)

    pr = p * sup_f
    yt = y * sup_f
    inter = (pr * yt).sum()
    denom = pr.sum() + yt.sum()
    l_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return l_bce + 0.5 * l_dice


def compute_sft_loss(logits: torch.Tensor, labels: torch.Tensor, loss_mode: str = "hardneg", margin: int = 32) -> torch.Tensor:
    if loss_mode == "bce_dice":
        return central192_bce_dice_calibrated(logits, labels, margin=margin)
    if loss_mode == "cal_hardneg":
        return central192_cal_hardneg_bce_dice(logits, labels, margin=margin)
    return central192_hardneg_bce_dice_fast(logits, labels, margin=margin)


class MultiScrollDense256Bank:
    """Balanced 6-scroll dense reader-v2 pack + optional human Studio donor tiles (zero held-out leakage)."""

    def __init__(
        self,
        dense_pack_dir: Path | None,
        studio_frac: float = 0.20,
        donor_pack: Path | None = None,
        scroll_balance: str = "uniform",
        human_scroll_balance: str = "none",
        no_studio_val: bool = False,
        block_share_frac: float = 1.0,
        block_share_seed: int = 0,
    ):
        self.studio_frac = float(studio_frac)
        self.dense_tr_scrolls: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        self.dense_va_items: list[tuple[np.ndarray, np.ndarray]] = []
        self.scroll_probs: np.ndarray | None = None

        rng_bs = np.random.default_rng(block_share_seed + 777)
        if self.studio_frac < 0.999 and dense_pack_dir is not None:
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
                for i in va_idx[:48]:
                    self.dense_va_items.append((cts[i], mks[i]))

            assert self.dense_tr_scrolls, f"No dense shards found in {dense_pack_dir}"
            counts = np.array([len(x[3]) for x in self.dense_tr_scrolls], dtype=np.float64)
            if scroll_balance == "sqrt":
                w = np.sqrt(counts)
            else:
                w = np.ones_like(counts)
            self.scroll_probs = w / w.sum()
            n_tr_dense = int(counts.sum())
            w_str = ", ".join(f"{x[0]}:{len(x[3])}({p:.0%})" for x, p in zip(self.dense_tr_scrolls, self.scroll_probs))
            print(
                f"Loaded {len(self.dense_tr_scrolls)}-scroll dense pack ({scroll_balance}): "
                f"{n_tr_dense} train slabs [{w_str}], {len(self.dense_va_items)} segment-disjoint val slabs",
                flush=True,
            )

        # Optional human-annotated Studio training tiles (PHerc0814 + PHerc0009B, or prod all-human pack)
        self.studio_tr: list[dict] = []
        self.studio_va: list[dict] = []
        self.studio_tr_by_scroll: list[tuple[str, list[dict]]] = []
        self.studio_scroll_cdf: np.ndarray | None = None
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
            if no_studio_val:
                self.studio_va = []
                self.studio_tr = [items[i] for i in idx]
            else:
                nv = max(1, int(round(len(items) * 0.10)))
                self.studio_va = [items[i] for i in idx[:nv]]
                self.studio_tr = [items[i] for i in idx[nv:]]
            if block_share_frac < 0.999:
                keep_s = max(64, int(round(len(self.studio_tr) * block_share_frac)))
                sel_s = rng_bs.choice(len(self.studio_tr), size=keep_s, replace=False)
                self.studio_tr = [self.studio_tr[i] for i in sel_s]
            if human_scroll_balance in ("sqrt", "uniform"):
                by_sc: dict[str, list[dict]] = {}
                for it in self.studio_tr:
                    by_sc.setdefault(it["scroll"], []).append(it)
                self.studio_tr_by_scroll = sorted(by_sc.items())
                sc_cnts = np.array([len(v) for _, v in self.studio_tr_by_scroll], dtype=np.float64)
                w_sc = np.sqrt(sc_cnts) if human_scroll_balance == "sqrt" else np.ones_like(sc_cnts)
                p_sc = w_sc / w_sc.sum()
                self.studio_scroll_cdf = np.cumsum(p_sc)
                bal_str = " [" + ", ".join(f"{sc}:{len(v)}({p:.0%})" for (sc, v), p in zip(self.studio_tr_by_scroll, p_sc)) + "]"
            else:
                bal_str = ""
            print(
                f"Loaded Studio human donor bank (studio_frac={self.studio_frac:.0%}, hbal={human_scroll_balance}): "
                f"{len(self.studio_tr)} train tiles{bal_str}, {len(self.studio_va)} held-out val tiles",
                flush=True,
            )

    def fill_train_batch(self, bufs: list[np.ndarray], rng: np.random.Generator) -> None:
        raw_out, lab_out = bufs[0], bufs[1]  # (B, 16, 320, 320), (B, 320, 320) uint8
        b, d_out, h_out, w_out = raw_out.shape
        n_sc = len(self.dense_tr_scrolls)
        cdf = np.cumsum(self.scroll_probs) if self.scroll_probs is not None else None
        for i in range(b):
            use_studio = (not self.dense_tr_scrolls) or (self.studio_tr and float(rng.random()) < self.studio_frac)
            if use_studio:
                if self.studio_scroll_cdf is not None:
                    hs_idx = min(int(np.searchsorted(self.studio_scroll_cdf, float(rng.random()), side="right")), len(self.studio_tr_by_scroll) - 1)
                    sc_items = self.studio_tr_by_scroll[hs_idx][1]
                    it = sc_items[int(rng.integers(0, len(sc_items)))]
                else:
                    it = self.studio_tr[int(rng.integers(0, len(self.studio_tr)))]
                ct, msk = it["ct"], it["mask"]  # (16, 512, 512), (512, 512)
                th, tw = msk.shape
                y0 = int(rng.integers(0, th - h_out + 1))
                x0 = int(rng.integers(0, tw - w_out + 1))
                raw_out[i] = ct[:, y0 : y0 + h_out, x0 : x0 + w_out]
                lab_out[i] = msk[y0 : y0 + h_out, x0 : x0 + w_out]
            else:
                if cdf is not None:
                    sc_idx = int(np.searchsorted(cdf, float(rng.random()), side="right"))
                    sc_idx = min(sc_idx, n_sc - 1)
                else:
                    sc_idx = int(rng.integers(0, n_sc))
                _, cts, mks, tr_idx = self.dense_tr_scrolls[sc_idx]
                k = int(tr_idx[int(rng.integers(0, len(tr_idx)))])
                ct = cts[k]  # (22, 320, 320)
                d = ct.shape[0]
                # True zero-clamp +-3 depth jitter inside 22 z-planes!
                z0 = int(rng.integers(0, d - d_out + 1)) if d > d_out else 0
                raw_out[i] = ct[z0 : z0 + d_out]
                lab_out[i] = mks[k]


@torch.no_grad()
def eval_val_metrics(
    model_eval,
    bank: MultiScrollDense256Bank,
    batch_size: int,
    device: str,
    use_triton: bool,
    loss_mode: str = "hardneg",
    margin: int = 32,
    crop_size: int = 256,
    slab_size: int = 320,
) -> dict:
    """Deterministic full-set validation loss, exact 4096-bin AP, and bare_p (independent of micro-batch!)."""
    model_eval.eval()
    out = {}
    n_bins = 4096
    for name, items, is_st in (("dense_val", bank.dense_va_items, False), ("studio_val", bank.studio_va, True)):
        if not items:
            continue
        n_tot = len(items)
        pos_h = np.zeros(n_bins, dtype=np.float64)
        neg_h = np.zeros(n_bins, dtype=np.float64)
        loss_sum = 0.0
        n_seen = 0
        bare_p_sum = 0.0
        bare_n = 0
        for s0 in range(0, n_tot, batch_size):
            chunk = items[s0 : s0 + batch_size]
            nb = len(chunk)
            raw_np = np.empty((batch_size, 16, slab_size, slab_size), dtype=np.uint8)
            lab_np = np.empty((batch_size, slab_size, slab_size), dtype=np.uint8)
            for j in range(batch_size):
                item = chunk[j] if j < nb else chunk[0]
                if is_st:
                    ct, msk = item["ct"], item["mask"]
                    y0 = (msk.shape[0] - slab_size) // 2
                    x0 = (msk.shape[1] - slab_size) // 2
                    raw_np[j] = ct[:, y0 : y0 + slab_size, x0 : x0 + slab_size]
                    lab_np[j] = msk[y0 : y0 + slab_size, x0 : x0 + slab_size]
                else:
                    ct, msk = item
                    z0 = max(0, (ct.shape[0] - 16) // 2)
                    raw_np[j] = ct[z0 : z0 + 16]
                    lab_np[j] = msk
            raw_u8 = torch.from_numpy(raw_np).to(device, non_blocking=True)
            lab_u8 = torch.from_numpy(lab_np).to(device, non_blocking=True)
            x, y = augment_sft_batch_fast(
                raw_u8, lab_u8, augment=False, depth_jitter=0, slice_drop_prob=0.0,
                mad_mode="exact_384", use_triton=use_triton, out_size=crop_size,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model_eval(x)[:nb]
            yv = y[:nb]
            loss_sum += float(compute_sft_loss(lg, yv, loss_mode=loss_mode, margin=margin).item()) * nb
            n_seen += nb

            h, w = lg.shape[-2], lg.shape[-1]
            p_c = torch.sigmoid(lg[:, margin : h - margin, margin : w - margin].float()).cpu().numpy()
            l_c = yv[:, margin : h - margin, margin : w - margin].cpu().numpy()
            sup = l_c > 0
            if sup.any():
                ps = p_c[sup]
                ys = (l_c[sup] == 2)
                bins = np.clip((ps * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)
                pos_h += np.bincount(bins[ys], minlength=n_bins)
                neg_h += np.bincount(bins[~ys], minlength=n_bins)
                bare_p_sum += float(ps[~ys].sum())
                bare_n += int((~ys).sum())
        out[name] = round(loss_sum / max(n_seen, 1), 4)
        out[f"{name}_ap"] = round(float(_hist_ap_from_counts(pos_h, neg_h)), 4)
        out[f"{name}_bare"] = round(bare_p_sum / max(bare_n, 1), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dense-pack", default=str(ROOT / "data/reader_v2_256_pack"))
    ap.add_argument("--donor-pack", default=None, help="Optional pre-packed Studio donor mmap dir (for mcr.local)")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/foundation/sft_256_multiscroll"))
    ap.add_argument("--enc-ckpt", default=None, help="Optional pretrained 256px SSL encoder checkpoint")
    ap.add_argument("--init-ckpt", default=None, help="Optional full segmentation checkpoint for stage-2 (e.g. 256->384) fine-tuning")
    ap.add_argument("--crop-size", type=int, default=256, help="Output crop size (256 or 384)")
    ap.add_argument("--slab-size", type=int, default=None, help="Input slab size (default crop_size + 64, i.e. 320 or 448)")
    ap.add_argument("--yarn-base-grid", type=int, default=None, help="Enable 2D-YaRN with this base bottleneck grid (e.g. 32 for 256->384)")
    ap.add_argument("--studio-frac", type=float, default=0.20, help="Fraction of human Studio 0814+0009B tiles mixed in")
    ap.add_argument("--loss-mode", choices=["hardneg", "bce_dice", "cal_hardneg"], default="hardneg")
    ap.add_argument("--scroll-balance", choices=["uniform", "sqrt"], default="uniform")
    ap.add_argument("--human-scroll-balance", choices=["none", "sqrt", "uniform"], default="none")
    ap.add_argument("--no-studio-val", action="store_true", help="Use 100%% of donor_pack tiles for training (for PROD_ALL_SCROLLS only)")
    ap.add_argument("--trans-jitter", type=float, default=0.0, help="Spatial translation jitter in [-1,1] coords (e.g. 0.10 = +-16px)")
    ap.add_argument("--arch", choices=["looped", "looped_wide_full3d", "deep_full3d"], default="looped")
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
        Path(args.dense_pack) if args.studio_frac < 0.999 else None,
        studio_frac=args.studio_frac,
        donor_pack=Path(args.donor_pack) if args.donor_pack else None,
        scroll_balance=args.scroll_balance,
        human_scroll_balance=args.human_scroll_balance,
        no_studio_val=args.no_studio_val,
        block_share_frac=args.block_share_frac,
        block_share_seed=args.seed,
    )

    # Auto-inherit arch_kwargs from warm-start checkpoint when present (preserves rope_theta, ch, stem_mode, etc.)
    ckpt_meta = None
    for _ck in (args.init_ckpt, args.enc_ckpt):
        if _ck is not None:
            _raw = torch.load(_ck, map_location="cpu", weights_only=True)
            if isinstance(_raw, dict) and "arch_kwargs" in _raw:
                ckpt_meta = _raw
                break

    if args.arch == "deep_full3d":
        arch_cls = "ResUNetHybridDeep"
        arch_kw = (ckpt_meta or {}).get("arch_kwargs") or {
            "ch": (32, 64, 128, 256),
            "bot_w": 384,
            "enc_depths": (1, 2, 2, 2),
            "dec_depths": (2, 2, 1),
            "attn_layers": 4,
            "heads": 8,
            "stem_mode": "standard",
        }
        model = ResUNetHybridDeep(**arch_kw).to(device)
    elif args.arch == "looped_wide_full3d":
        arch_cls = "ResUNetHybridLooped"
        arch_kw = (ckpt_meta or {}).get("arch_kwargs") or {
            "ch": (32, 64, 128, 256),
            "bot_w": 384,
            "n_loops": args.n_loops,
            "cell_layers": 1,
            "stem_mode": "standard",
            "rope_theta": 200.0,
        }
        model = ResUNetHybridLooped(**arch_kw).to(device)
    else:
        arch_cls = "ResUNetHybridLooped"
        arch_kw = (ckpt_meta or {}).get("arch_kwargs") or {
            "ch": (24, 48, 96, 192),
            "bot_w": 320,
            "n_loops": args.n_loops,
            "cell_layers": 1,
            "fast_stem": True,
        }
        model = ResUNetHybridLooped(**arch_kw).to(device)
    if args.init_ckpt is not None:
        raw_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        init_sd = raw_init["state_dict"] if isinstance(raw_init, dict) and "state_dict" in raw_init else raw_init
        init_sd = {k.replace("_orig_mod.", ""): v for k, v in init_sd.items()}
        missing, unexpected = model.load_state_dict(init_sd, strict=True)
        print(f"  Loaded full warm-start checkpoint from {args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    elif args.enc_ckpt is not None:
        sd = torch.load(args.enc_ckpt, map_location="cpu", weights_only=True)
        enc_sd = sd["enc"] if isinstance(sd, dict) and "enc" in sd else sd
        enc_sd = {k.replace("_orig_mod.", ""): v for k, v in enc_sd.items()}
        missing, unexpected = model.encoder.load_state_dict(enc_sd, strict=True)
        print(f"  Loaded pretrained 256px encoder from {args.enc_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    if args.yarn_base_grid is not None and args.yarn_base_grid > 0:
        n_y = enable_yarn_2d(model, base_grid=args.yarn_base_grid)
        print(f"  Enabled 2D-YaRN (base_grid={args.yarn_base_grid}) on {n_y} RoPE2D modules", flush=True)

    enable_bf16_groupnorm(model)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    if args.enc_ckpt is not None and args.init_ckpt is None:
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

    slab_size = int(args.slab_size) if args.slab_size is not None else (args.crop_size + 64)
    model_fwd = torch.compile(model, mode="default") if args.compile_model else model
    ema_fwd = torch.compile(ema, mode="default") if args.compile_model else ema
    n_params = sum(p.numel() for p in model.parameters())

    init_tag = "INIT_CKPT" if args.init_ckpt else ("YES" if args.enc_ckpt else "SCRATCH")
    print(
        f"\n=== {args.crop_size}px Multi-Scroll Dense SFT [{args.tag} | {arch_cls} ({n_params/1e6:.2f}M) | "
        f"seed={args.seed} | steps={args.steps} | batch={args.batch} ({args.micro_batch}x{accum}) | "
        f"slab={slab_size} crop={args.crop_size} yarn={args.yarn_base_grid} loss={args.loss_mode} bal={args.scroll_balance} "
        f"tj={args.trans_jitter} studio={args.studio_frac:.0%} | init={init_tag} | compile={args.compile_model} triton={args.use_triton}] ===",
        flush=True,
    )

    specs = [((args.micro_batch, 16, slab_size, slab_size), torch.uint8), ((args.micro_batch, slab_size, slab_size), torch.uint8)]
    t0 = time.monotonic()
    t_win = t0
    t_data_acc = 0.0
    n_log = 0
    loss_acc = torch.zeros((), device=device)
    logs = []
    best_val_ap = -1.0
    best_val_step = 0
    val_ap_key = "dense_val_ap" if bank.dense_va_items else "studio_val_ap"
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
                    slice_drop_prob=0.15, mad_mode="exact_384", use_triton=args.use_triton,
                    out_size=args.crop_size, trans_jitter=args.trans_jitter,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model_fwd(x)
                loss = compute_sft_loss(lg, y, loss_mode=args.loss_mode)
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
                val_d = (
                    eval_val_metrics(
                        ema_fwd, bank, args.micro_batch, device, args.use_triton,
                        loss_mode=args.loss_mode, crop_size=args.crop_size, slab_size=slab_size,
                    )
                    if (step % 500 == 0 or step == args.steps)
                    else {}
                )
                model.train()
                best_mark = ""
                if val_ap_key in val_d and val_d[val_ap_key] > best_val_ap:
                    best_val_ap = val_d[val_ap_key]
                    best_val_step = step
                    ck_best = out_dir / f"{args.tag}_s{args.seed}_best_val_ema.pt"
                    torch.save(
                        {"state_dict": ema.state_dict(), "arch_cls": arch_cls, "arch_kwargs": arch_kw, "crop_size": args.crop_size, "yarn_base_grid": args.yarn_base_grid, "step": step, val_ap_key: best_val_ap},
                        ck_best,
                    )
                    best_mark = " *BEST*"
                vstr = " ".join(f"{k}={v:.4f}" for k, v in val_d.items())
                print(
                    f"  [SFT{args.crop_size} {args.tag} s{args.seed}] step={step:5d}/{args.steps} sup={lv:.4f} {vstr}{best_mark} | "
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
                torch.save({"state_dict": ema.state_dict(), "arch_cls": arch_cls, "arch_kwargs": arch_kw, "crop_size": args.crop_size, "yarn_base_grid": args.yarn_base_grid, "step": step}, ck5)
                print(f"  Saved intermediate checkpoint: {ck5}", flush=True)

    torch.save(
        {
            "state_dict": ema.state_dict(),
            "arch_cls": arch_cls,
            "arch_kwargs": arch_kw,
            "crop_size": args.crop_size,
            "yarn_base_grid": args.yarn_base_grid,
            "steps": args.steps,
            "seed": args.seed,
            "enc_ckpt": str(args.enc_ckpt) if args.enc_ckpt else None,
            "init_ckpt": str(args.init_ckpt) if args.init_ckpt else None,
            "loss_mode": args.loss_mode,
            "scroll_balance": args.scroll_balance,
            "trans_jitter": args.trans_jitter,
            "studio_frac": args.studio_frac,
            "block_share_frac": args.block_share_frac,
            "best_val_ap": best_val_ap,
            "best_val_step": best_val_step,
        },
        ckpt_final,
    )
    (out_dir / f"{args.tag}_s{args.seed}_log.json").write_text(
        json.dumps({"tag": args.tag, "seed": args.seed, "arch_cls": arch_cls, "loss_mode": args.loss_mode, "best_val_ap": best_val_ap, "best_val_step": best_val_step, "steps": args.steps, "elapsed_s": round(time.monotonic() - t0, 1), "logs": logs}, indent=2)
    )
    print(f"=== FINISHED {args.tag} s{args.seed} (best {val_ap_key}={best_val_ap:.4f} @ step {best_val_step}) in {(time.monotonic()-t0)/60:.1f} min -> {ckpt_final} ===", flush=True)


if __name__ == "__main__":
    main()
