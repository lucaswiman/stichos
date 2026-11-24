"""Phase 1: Train 64x64x16 WideInkSegmenter arms until training & val loss stabilize, then remeasure."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plane_scale_train import write_json
from plane_ssl import ROOT, init
from wide_dense_adapt import (
    WideInkSegmenter,
    infer_dense_map_wide,
    load_pherc1447_winding,
    load_supervised_studio_tiles,
    masked_bce_dice,
    sample_dense_batch,
)
from wide_dense_pretrain import OUT, TRAIN_SCROLLS, WideDenseViT


def split_train_val_tiles(items, val_frac=0.12):
    """Hold out ~12% of datasets per training scroll to monitor donor generalization & stabilization."""
    by_scroll_ds = {}
    for it in items:
        by_scroll_ds.setdefault(it["scroll"], set()).add(it["dataset"])
    val_ds = set()
    for sc, dss in sorted(by_scroll_ds.items()):
        ordered = sorted(dss)
        n_val = max(2, int(round(len(ordered) * val_frac)))
        val_ds.update(ordered[:n_val])
    tr = [it for it in items if it["dataset"] not in val_ds]
    va = [it for it in items if it["dataset"] in val_ds]
    print(f"Split donor tiles: {len(tr)} train, {len(va)} donor-val (across {len(val_ds)} held-out donor datasets)", flush=True)
    return tr, va


def train_until_stable(mode, pretrain_ckpt, train_items, val_items, eval_841, eval_1447, max_steps=20000, min_steps=12000, batch_size=32, device="cuda"):
    print(f"\n=== CONVERGENCE RUN: {mode} (min={min_steps}, max={max_steps}) ===", flush=True)
    init(31)
    backbone = WideDenseViT(width=192, depth=6, heads=6)
    if mode != "scratch":
        backbone.load_state_dict(torch.load(pretrain_ckpt, map_location="cpu", weights_only=True))
    model = WideInkSegmenter(backbone, mode).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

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

    warmup = 400
    base_lrs = [g["lr"] for g in opt.param_groups]
    rng = np.random.default_rng(2026)

    # Fixed donor validation batches (deterministic across all steps & arms)
    rng_v = np.random.default_rng(9991)
    val_batches = [sample_dense_batch(val_items, batch_size, rng_v, device, continuous_rot=False) for _ in range(16)]

    t0 = time.monotonic()
    history = []
    window_losses = []
    best_tr_win = float("inf")
    quiet_windows = 0
    final_step = max_steps

    for step in range(1, max_steps + 1):
        scale = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, max_steps - warmup)))
        for g, blr in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = blr * scale

        model.train()
        if mode in ("frozen_linear", "attn_adapter"):
            model.backbone.eval()

        x, lb = sample_dense_batch(train_items, batch_size, rng, device, continuous_rot=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x)
            loss = masked_bce_dice(logits, lb)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
        opt.step()
        window_losses.append(float(loss.detach()))

        if step % 1000 == 0 or step == max_steps:
            tr_mean = float(np.mean(window_losses))
            window_losses.clear()
            model.eval()
            with torch.inference_mode():
                vl = []
                for vx, vlb in val_batches:
                    with torch.autocast("cuda", torch.bfloat16):
                        vl.append(float(masked_bce_dice(model(vx), vlb)))
                val_mean = float(np.mean(vl))
            elapsed = time.monotonic() - t0
            history.append({"step": step, "sec": round(elapsed, 1), "train_loss": tr_mean, "donor_val_loss": val_mean, "lr": opt.param_groups[-1]["lr"]})
            rel_drop = (best_tr_win - tr_mean) / max(best_tr_win, 1e-6) if best_tr_win < float("inf") else 1.0
            if tr_mean < best_tr_win * 0.995:  # > 0.5% improvement
                best_tr_win = tr_mean
                quiet_windows = 0
            else:
                quiet_windows += 1
            print(
                f"  [{mode:14s}] step={step:5d}/{max_steps} ({elapsed:5.1f}s) tr_loss={tr_mean:.4f} val_loss={val_mean:.4f} quiet={quiet_windows}",
                flush=True,
            )
            if step >= min_steps and quiet_windows >= 3:
                final_step = step
                print(f"  [{mode}] Training loss stabilized at step {step} (<0.5% drop over 3x1000-step windows).", flush=True)
                break

    # Evaluate zero-shot on unseen PHerc0841
    preds_841, truth_841 = [], []
    for it in eval_841:
        pmap = infer_dense_map_wide(model, it["ct"], it["q10"], it["iqr"], stride=32, device=device)
        m = it["mask"] > 0
        preds_841.append(pmap[m])
        truth_841.append(it["mask"][m] == 2)
    p841, t841 = np.concatenate(preds_841), np.concatenate(truth_841)
    res = {
        "trainable_params": int(trainable),
        "final_step": int(final_step),
        "history": history,
        "PHerc0841": {
            "ap": float(average_precision_score(t841, p841)),
            "auc": float(roc_auc_score(t841, p841)),
            "prev": float(t841.mean()),
        },
    }

    # Evaluate zero-shot on unseen PHerc1447 (w058 raw + depth-aligned +4 planes, w060 raw + rev null)
    viz_w058_aligned = None
    for w_item in eval_1447:
        pmap = infer_dense_map_wide(model, w_item["ct"], w_item["q10"], w_item["iqr"], stride=32, device=device)
        pmap_rev = infer_dense_map_wide(model, w_item["ct"][::-1].copy(), w_item["q10"], w_item["iqr"], stride=32, device=device)
        m = w_item["mask"]
        entry = {
            "ap": float(average_precision_score(w_item["ink"][m], pmap[m])),
            "auc": float(roc_auc_score(w_item["ink"][m], pmap[m])),
            "rev_auc_null": float(roc_auc_score(w_item["ink"][m], pmap_rev[m])),
        }
        if w_item["name"] == "PHerc1447_w058":
            idx_sh = np.clip(np.arange(16) - 4, 0, 15)
            pmap_sh = infer_dense_map_wide(model, w_item["ct"][idx_sh], w_item["q10"], w_item["iqr"], stride=32, device=device)
            entry["aligned_p4_ap"] = float(average_precision_score(w_item["ink"][m], pmap_sh[m]))
            entry["aligned_p4_auc"] = float(roc_auc_score(w_item["ink"][m], pmap_sh[m]))
            viz_w058_aligned = pmap_sh
        res[w_item["name"]] = entry

    print(
        f"  RESULT [{mode:14s} @ {final_step:5d}] "
        f"PHerc0841 AP={res['PHerc0841']['ap']:.3f} AUC={res['PHerc0841']['auc']:.3f} | "
        f"1447_w060 AP={res['PHerc1447_w060']['ap']:.3f} AUC={res['PHerc1447_w060']['auc']:.3f} (rev={res['PHerc1447_w060']['rev_auc_null']:.3f}) | "
        f"1447_w058 raw={res['PHerc1447_w058']['auc']:.3f}, aligned(+4) AP={res['PHerc1447_w058']['aligned_p4_ap']:.3f} AUC={res['PHerc1447_w058']['aligned_p4_auc']:.3f}",
        flush=True,
    )
    torch.save(model.state_dict(), OUT / f"seg_{mode}_converged.pt")
    return res, viz_w058_aligned


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrain-ckpt", type=Path, default=OUT / "wide_vit_8000.pt")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--min-steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    print("Loading larger donor pool (250 tiles/scroll) + unseen PHerc0841 & PHerc1447...", flush=True)
    all_donors = load_supervised_studio_tiles(TRAIN_SCROLLS, max_tiles_per_scroll=250, seed=42)
    train_items, val_items = split_train_val_tiles(all_donors, val_frac=0.12)
    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_winding("w058"), load_pherc1447_winding("w060")]

    results = {}
    viz = {}
    for mode in ("attn_adapter", "unfreeze_top2", "scratch"):
        res, vm = train_until_stable(
            mode,
            args.pretrain_ckpt,
            train_items,
            val_items,
            eval_841,
            eval_1447,
            max_steps=args.max_steps,
            min_steps=args.min_steps,
            batch_size=args.batch,
        )
        results[mode] = res
        viz[mode] = vm

    write_json(OUT / "converged_results.json", results)
    print(f"\nSaved Phase 1 converged results to {OUT / 'converged_results.json'}", flush=True)


if __name__ == "__main__":
    main()
