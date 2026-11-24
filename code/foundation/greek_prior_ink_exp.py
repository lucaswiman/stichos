"""Hypothesis (2) Experiment: Does the 1st-century Ancient Greek writing prior (LetterSeg)
improve zero-shot CT ink detection on an unseen scroll (PHerc. 1447)?

Part 1 (Test-Time Greek-Prior Refinement — Mechanism 2B):
  - Label-free 8-view dihedral orientation selection via LetterSeg on cached zero-shot maps.
  - Whole-map LetterSeg ink & letter-ness posterior blended with CT ink probabilities.
  - Strict reversed-depth (ct[::-1]) hallucination control on every model & blend weight.

Part 2 (Cross-Winding Unsupervised Greek-Prior Self-Training — Mechanism 2C):
  - Fold 1: adapt strictly on unlabeled PHerc. 1447 w058 CT (+ donor replay) -> evaluate unseen w060 & PHerc0841.
  - Fold 2: adapt strictly on unlabeled PHerc. 1447 w060 CT (+ donor replay) -> evaluate unseen w058 & PHerc0841.
  - Causal 4-arm ablation per fold:
      (1) baseline (unadapted zero-shot)
      (2) raw_conf_selftrain (NO Greek prior: raw CT probability thresholding + donor replay)
      (3) greek_prior_selftrain (LetterSeg ink+letter-gated positive strokes & non-letter bare suppression + donor replay)
      (4) rev_null_control (identical greek_prior_selftrain on reversed-depth CT -> checks zero hallucination)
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
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

import letterseg as LSM
import pages as PG
from letterseg_v4 import LetterSegV4
from locked_eval import CACHE, load_letterseg_suites, load_pherc1447_locked, load_stored_1447_map, sigmoid_np
from plane_scale_train import write_json
from plane_ssl import init
from repro_seamless_eval import infer_seamless, seam_ratio
from resunet_384_wholeletter import (
    OUT as OUT384,
    ResUNet384Seg,
    central320_bce_dice,
    infer_seamless_384,
    load_all_donor_tiles_with_bare,
    prepare_mad_dz_16,
    sample_batch_384,
)
from resunet_pretrain_and_scale import OUT as GATE_DIR, ResUNetHybridSeg
from wide_dense_adapt import load_supervised_studio_tiles
from wide_dense_converge import split_train_val_tiles
from wide_dense_pretrain import TRAIN_SCROLLS

OUT = ROOT / "outputs/foundation/greek_prior_ink"
ART_FIG = Path("/home/lucaswiman/.gemini/antigravity-cli/brain/2f124006-2c4d-4d35-8161-3438144e3d8e/figures")


def view_dihedral(arr, k):
    """Apply dihedral transform k in 0..7 (k>=4 mirrors horizontally first, then k%4 90-deg CCW rotations)."""
    a = arr[:, ::-1] if k >= 4 else arr
    return np.ascontiguousarray(np.rot90(a, k % 4))


def inv_dihedral(arr, k):
    """Exact inverse of view_dihedral(arr, k)."""
    a = np.rot90(arr, -(k % 4))
    a = a[:, ::-1] if k >= 4 else a
    return np.ascontiguousarray(a)


@torch.inference_mode()
def infer_letterseg_whole_map(nets_dict, prob_hw, res=192, stride=256, device="cuda"):
    """Whole-map LetterSeg inference returning (ink_hw, letness_hw, ctr_4, cls_4) averaged over fold A & B."""
    h0, w0 = prob_hw.shape
    h, w = max(h0, 1024), max(w0, 1024)
    clean = np.nan_to_num(prob_hw.astype(np.float32), nan=0.0)
    T = torch.zeros((h, w), device=device, dtype=torch.float32)
    T[:h0, :w0] = torch.from_numpy(np.ascontiguousarray(clean)).to(device)

    ys = sorted(set(list(range(0, h - 1023, stride)) + [h - 1024]))
    xs = sorted(set(list(range(0, w - 1023, stride)) + [w - 1024]))
    coords = [(y, x) for y in ys for x in xs]

    h4, w4 = h // 4, w // 4
    ink4 = torch.zeros((h4, w4), device=device, dtype=torch.float32)
    let4 = torch.zeros((h4, w4), device=device, dtype=torch.float32)
    ctr4 = torch.zeros((h4, w4), device=device, dtype=torch.float32)
    cls4 = torch.zeros((24, h4, w4), device=device, dtype=torch.float32)
    cnt4 = torch.zeros((h4, w4), device=device, dtype=torch.float32)

    nets = list(nets_dict.values())
    for i in range(0, len(coords), 16):
        bc = coords[i : i + 16]
        x_in = torch.stack([F.interpolate(T[y : y + 1024, x : x + 1024][None, None], size=res, mode="area")[0] for y, x in bc])
        x_in = PG.soft_rank(x_in).view(len(bc), 1, res, res)
        zi_m = torch.zeros((len(bc), 256, 256), device=device)
        zl_m = torch.zeros((len(bc), 256, 256), device=device)
        zh_m = torch.zeros((len(bc), 256, 256), device=device)
        zc_m = torch.zeros((len(bc), 24, 256, 256), device=device)
        for net in nets:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zi, zc, zh = net(x_in)
            pi = F.interpolate(torch.sigmoid(zi.float()), size=256, mode="bilinear", align_corners=False)[:, 0]
            pc_all = F.interpolate(F.softmax(zc.float(), dim=1), size=256, mode="bilinear", align_corners=False)
            ph = F.interpolate(torch.sigmoid(zh.float()), size=256, mode="bilinear", align_corners=False)[:, 0]
            zi_m += pi / len(nets)
            zl_m += (1.0 - pc_all[:, 24]) / len(nets)
            zc_m += pc_all[:, :24] / len(nets)
            zh_m += ph / len(nets)
        for j, (y, x) in enumerate(bc):
            sl = (slice(y // 4, y // 4 + 256), slice(x // 4, x // 4 + 256))
            ink4[sl] += zi_m[j]
            let4[sl] += zl_m[j]
            ctr4[sl] += zh_m[j]
            cls4[(slice(None),) + sl] += zc_m[j]
            cnt4[sl] += 1.0

    cnt4 = cnt4.clamp_min(1.0)
    ink4 = (ink4 / cnt4)[: h0 // 4 + 1, : w0 // 4 + 1]
    let4 = (let4 / cnt4)[: h0 // 4 + 1, : w0 // 4 + 1]
    ctr4 = (ctr4 / cnt4)[: h0 // 4 + 1, : w0 // 4 + 1]
    cls4 = (cls4 / cnt4)[:, : h0 // 4 + 1, : w0 // 4 + 1]

    ink_hw = F.interpolate(ink4[None, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    let_hw = F.interpolate(let4[None, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return ink_hw, let_hw, ctr4, cls4, ink4


@torch.inference_mode()
def orientation_criterion(ctr4, cls4, ink4):
    """Label-free orientation score (mean naming confidence * center strength across top-40 non-max peaks)."""
    pk = (ctr4 == F.max_pool2d(ctr4[None, None], 71, 1, 35)[0, 0]) & (ctr4 > 0.03)
    ys, xs = torch.nonzero(pk, as_tuple=True)
    if len(ys) == 0:
        return {"ctr": 0.0, "share": 0.0, "score": 0.0, "n_peaks": 0}
    ord_i = torch.argsort(ctr4[ys, xs], descending=True)[:40]
    ctrs, shares = [], []
    h4, w4 = ctr4.shape
    for idx in ord_i.tolist():
        cy, cx = int(ys[idx]), int(xs[idx])
        ctrs.append(float(ctr4[cy, cx]))
        a, b = max(0, cy - 20), min(h4, cy + 21)
        c, d = max(0, cx - 20), min(w4, cx + 21)
        sc = (cls4[:, a:b, c:d] * ink4[a:b, c:d]).sum((1, 2))
        shares.append(float(sc.max() / sc.sum().clamp_min(1e-8)))
    mc, ms = float(np.mean(ctrs)), float(np.mean(shares))
    return {"ctr": mc, "share": ms, "score": mc * ms, "n_peaks": len(ctrs)}


def select_best_view_and_refine(nets_dict, prob_hw, res=192, device="cuda"):
    """Label-free selection among 8 dihedral views -> returns best_k, view_scores, (ink_hw, let_hw) in original coords."""
    best_k = 0
    best_sc = -1.0
    best_out = None
    view_scores = {}
    for k in range(8):
        pv = view_dihedral(prob_hw, k)
        ink_v, let_v, ctr4, cls4, ink4 = infer_letterseg_whole_map(nets_dict, pv, res=res, stride=384, device=device)
        cr = orientation_criterion(ctr4, cls4, ink4)
        view_scores[str(k)] = cr
        if cr["score"] > best_sc:
            best_sc = cr["score"]
            best_k = k
            best_out = (ink_v, let_v)
    # Re-run selected view at finer stride=256 for crisp refinement
    pv = view_dihedral(prob_hw, best_k)
    ink_v, let_v, _, _, _ = infer_letterseg_whole_map(nets_dict, pv, res=res, stride=256, device=device)
    return best_k, view_scores, inv_dihedral(ink_v, best_k), inv_dihedral(let_v, best_k)


def run_part1_test_time_refinement(w58, w60, ls_suites, suite_names, device="cuda"):
    """Mechanism 2B: Does blending CT ink probabilities with LetterSeg's Greek-prior ink head boost AP/AUC on fwd while keeping rev at ~0.50?"""
    print("\n================ PART 1: TEST-TIME GREEK-PRIOR REFINEMENT (Mechanism 2B) ================", flush=True)
    eval_maps = {}
    # Load argus + our cached maps from locked_eval
    eval_maps["argus-v3"] = {
        "w058_fwd": load_stored_1447_map(w58, "argus"),
        "w058_rev": load_stored_1447_map(w58, "argus_rev"),
        "w060_fwd": load_stored_1447_map(w60, "argus"),
        "w060_rev": load_stored_1447_map(w60, "argus_rev"),
    }
    for mname in ("scratch_scaled_100pct", "pretrained_base_100pct", "resunet384_scratch", "resunet384_pretrained"):
        cfp = CACHE / f"{mname}.npz"
        if cfp.exists():
            z = np.load(cfp)
            eval_maps[mname] = {
                "w058_fwd": z["w058_fwd"].astype(np.float32),
                "w058_rev": z["w058_rev"].astype(np.float32),
                "w060_fwd": z["w060_fwd"].astype(np.float32),
                "w060_rev": z["w060_rev"].astype(np.float32),
            }

    part1 = {}
    saved_ls_maps = {}  # (suite, model, wn, dir) -> (ink_hw, let_hw)

    for sname in suite_names:
        if sname not in ls_suites:
            continue
        res, nets = ls_suites[sname]
        part1[sname] = {}
        print(f"\n--- LetterSeg Suite: {sname} (res={res}) ---", flush=True)
        for mname, mdict in eval_maps.items():
            part1[sname][mname] = {}
            for w_item in (w58, w60):
                wn = w_item["w"]
                m = w_item["mask"]
                ink_gt = w_item["ink"]
                pf = mdict[f"{wn}_fwd"]
                pr = mdict[f"{wn}_rev"]
                mf = m & np.isfinite(pf)
                mr = m & np.isfinite(pr)

                # Forward: label-free orientation selection + LetterSeg refinement
                bk_f, vs_f, ls_ink_f, ls_let_f = select_best_view_and_refine(nets, pf, res=res, device=device)
                # Reversed null control: exact same pipeline on reversed-depth map
                bk_r, vs_r, ls_ink_r, ls_let_r = select_best_view_and_refine(nets, pr, res=res, device=device)
                saved_ls_maps[(sname, mname, wn, "fwd")] = (ls_ink_f, ls_let_f)
                saved_ls_maps[(sname, mname, wn, "rev")] = (ls_ink_r, ls_let_r)

                blends = {}
                for alpha in (0.0, 0.15, 0.25, 0.35, 0.50, 0.70, 1.0):
                    bf = (1.0 - alpha) * pf + alpha * ls_ink_f
                    br = (1.0 - alpha) * pr + alpha * ls_ink_r
                    blends[f"lin_{alpha:.2f}"] = {
                        "fwd_ap": float(average_precision_score(ink_gt[mf], bf[mf])),
                        "fwd_auc": float(roc_auc_score(ink_gt[mf], bf[mf])),
                        "rev_auc": float(roc_auc_score(ink_gt[mr], br[mr])),
                        "bare_p": float(bf[mf & (~ink_gt)].mean()),
                    }
                # Also multiplicative/letter-gated suppression of non-letter clutter blobs!
                for beta in (0.25, 0.45):
                    gf = pf * ((1.0 - beta) + beta * (0.35 + 0.65 * ls_ink_f))
                    gr = pr * ((1.0 - beta) + beta * (0.35 + 0.65 * ls_ink_r))
                    blends[f"gate_{beta:.2f}"] = {
                        "fwd_ap": float(average_precision_score(ink_gt[mf], gf[mf])),
                        "fwd_auc": float(roc_auc_score(ink_gt[mf], gf[mf])),
                        "rev_auc": float(roc_auc_score(ink_gt[mr], gr[mr])),
                        "bare_p": float(gf[mf & (~ink_gt)].mean()),
                    }

                base = blends["lin_0.00"]
                best_key = max((k for k in blends if k != "lin_0.00"), key=lambda k: blends[k]["fwd_ap"])
                best = blends[best_key]
                part1[sname][mname][w_item["name"]] = {
                    "best_view_fwd": bk_f,
                    "best_view_rev": bk_r,
                    "base": base,
                    "best_blend_key": best_key,
                    "best_blend": best,
                    "delta_ap": best["fwd_ap"] - base["fwd_ap"],
                    "delta_auc": best["fwd_auc"] - base["fwd_auc"],
                    "all_blends": blends,
                }
                print(
                    f"  [{sname:7s} | {mname:22s} | {wn}] view={bk_f} | "
                    f"base AP={base['fwd_ap']:.3f} AUC={base['fwd_auc']:.3f} (rev={base['rev_auc']:.2f}) -> "
                    f"{best_key} AP={best['fwd_ap']:.3f} ({best['fwd_ap']-base['fwd_ap']:+.4f}) "
                    f"AUC={best['fwd_auc']:.3f} ({best['fwd_auc']-base['fwd_auc']:+.4f}) (rev={best['rev_auc']:.2f}, bare={best['bare_p']:.2f})",
                    flush=True,
                )

    return part1, eval_maps, saved_ls_maps


def sample_pseudo_crop_384(ct_16hw, pseudo_hw, batch_size, rng, device):
    """Sample 384x384x16 crops from an unlabeled winding using its pseudo-label mask (0=ignore, 1=bare, 2=ink)."""
    _, h, w = ct_16hw.shape
    # Precompute valid crop centers that have meaningful pseudo-supervision
    has_ink = (pseudo_hw == 2)
    has_sup = (pseudo_hw > 0)
    raw = np.empty((batch_size, 16, 384, 384), dtype=np.uint8)
    lab = np.empty((batch_size, 384, 384), dtype=np.int64)
    ys_ink, xs_ink = np.nonzero(has_ink[192 : h - 192, 192 : w - 192])
    ys_sup, xs_sup = np.nonzero(has_sup[192 : h - 192, 192 : w - 192])
    ys_ink, xs_ink = ys_ink + 192, xs_ink + 192
    ys_sup, xs_sup = ys_sup + 192, xs_sup + 192

    for i in range(batch_size):
        use_ink = (len(ys_ink) > 0) and (rng.random() < 0.70)
        if use_ink:
            j = int(rng.integers(len(ys_ink)))
            cy = int(np.clip(ys_ink[j] + rng.integers(-96, 97), 192, h - 192))
            cx = int(np.clip(xs_ink[j] + rng.integers(-96, 97), 192, w - 192))
        else:
            j = int(rng.integers(len(ys_sup)))
            cy = int(np.clip(ys_sup[j], 192, h - 192))
            cx = int(np.clip(xs_sup[j], 192, w - 192))
        c = ct_16hw[:, cy - 192 : cy + 192, cx - 192 : cx + 192]
        m = pseudo_hw[cy - 192 : cy + 192, cx - 192 : cx + 192]
        k = int(rng.integers(4))
        fl = bool(rng.integers(2))
        if k:
            c = np.rot90(c, k, axes=(1, 2))
            m = np.rot90(m, k, axes=(0, 1))
        if fl:
            c = c[:, :, ::-1]
            m = m[:, ::-1]
        raw[i] = c
        lab[i] = m

    ct_t = torch.from_numpy(raw).to(device, dtype=torch.float32)
    lb_t = torch.from_numpy(lab).to(device, dtype=torch.long)
    # Mild intensity jitter for CT robustness
    gain = torch.as_tensor(rng.uniform(0.90, 1.10, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    bias = torch.as_tensor(rng.uniform(-8.0, 8.0, size=(batch_size, 1, 1, 1)), device=device, dtype=torch.float32)
    ct_t = (ct_t * gain + bias + torch.randn_like(ct_t) * 2.0).clamp(0.0, 255.0)
    return prepare_mad_dz_16(ct_t), lb_t


def make_pseudo_mask(p_ct, valid_hw, mode, ls_ink=None, ls_let=None):
    """Build uint8 pseudo-label mask (0=ignore, 1=bare, 2=ink) STRICTLY WITHOUT GROUND TRUTH."""
    pm = np.zeros(p_ct.shape, dtype=np.uint8)
    if mode == "raw_conf":
        # Pure CT confidence thresholding (NO Greek writing prior)
        pm[valid_hw & (p_ct <= 0.15)] = 1
        pm[valid_hw & (p_ct >= 0.72)] = 2
    elif mode == "greek_prior":
        # Greek writing prior (LetterSeg) gates ink strokes AND marks non-letter papyrus/clutter as bare!
        pm[valid_hw & (ls_ink <= 0.12) & (p_ct <= 0.65)] = 1
        pm[valid_hw & (p_ct >= 0.42) & (ls_ink >= 0.55) & (ls_let >= 0.40)] = 2
    else:
        raise ValueError(mode)
    return pm


def run_part2_cross_winding_selftrain(w58, w60, eval_841, eval_maps, saved_ls_maps, suite_name, steps=350, lr=4e-5, seed=0, device="cuda"):
    """Mechanism 2C: Cross-winding unsupervised self-training on PHerc. 1447 (w058 -> w060 and w060 -> w058)."""
    print(f"\n================ PART 2: CROSS-WINDING GREEK-PRIOR SELF-TRAINING (suite={suite_name}, steps={steps}) ================", flush=True)
    base_name = "resunet384_scratch"
    base_ckpt = OUT384 / "resunet384_scratch_best.pt"
    donor_all = load_all_donor_tiles_with_bare(TRAIN_SCROLLS)
    donor_tr, _ = split_train_val_tiles(donor_all)

    folds = [
        ("w058_to_w060", w58, w60),
        ("w060_to_w058", w60, w58),
    ]
    part2 = {"base_model": base_name, "letterseg_suite": suite_name, "steps": steps, "lr": lr, "folds": {}}

    for fold_name, src_w, tgt_w in folds:
        print(f"\n--- Fold {fold_name}: adapt unlabeled {src_w['name']} -> test unseen {tgt_w['name']} ---", flush=True)
        sw = src_w["w"]
        tw = tgt_w["w"]
        # Unlabeled valid region = non-zero CT (NO ground-truth certainty mask needed!)
        src_valid = (src_w["ct"].max(axis=0) > 5)

        p_src_fwd = eval_maps[base_name][f"{sw}_fwd"]
        p_src_rev = eval_maps[base_name][f"{sw}_rev"]
        ls_ink_f, ls_let_f = saved_ls_maps[(suite_name, base_name, sw, "fwd")]
        ls_ink_r, ls_let_r = saved_ls_maps[(suite_name, base_name, sw, "rev")]

        # Baseline target metrics
        m_t = tgt_w["mask"]
        ink_t = tgt_w["ink"]
        p_tgt_base_f = eval_maps[base_name][f"{tw}_fwd"]
        p_tgt_base_r = eval_maps[base_name][f"{tw}_rev"]
        fold_res = {
            "baseline": {
                "tgt_ap": float(average_precision_score(ink_t[m_t], p_tgt_base_f[m_t])),
                "tgt_auc": float(roc_auc_score(ink_t[m_t], p_tgt_base_f[m_t])),
                "tgt_rev_auc": float(roc_auc_score(ink_t[m_t], p_tgt_base_r[m_t])),
                "tgt_bare_p": float(p_tgt_base_f[m_t & (~ink_t)].mean()),
            }
        }
        print(
            f"  [baseline             ] {tgt_w['name']} AP={fold_res['baseline']['tgt_ap']:.3f} "
            f"AUC={fold_res['baseline']['tgt_auc']:.3f} (rev={fold_res['baseline']['tgt_rev_auc']:.2f}, bare={fold_res['baseline']['tgt_bare_p']:.2f})",
            flush=True,
        )

        arms = [
            ("raw_conf_selftrain", src_w["ct"], make_pseudo_mask(p_src_fwd, src_valid, "raw_conf"), False),
            ("greek_prior_selftrain", src_w["ct"], make_pseudo_mask(p_src_fwd, src_valid, "greek_prior", ls_ink_f, ls_let_f), False),
            ("rev_null_control", src_w["ct"][::-1].copy(), make_pseudo_mask(p_src_rev, src_valid, "greek_prior", ls_ink_r, ls_let_r), True),
        ]

        for arm_name, src_ct, pseudo_m, is_rev_arm in arms:
            n_bare = int((pseudo_m == 1).sum())
            n_ink = int((pseudo_m == 2).sum())
            # Also log precision/recall of pseudo-labels on src_w purely for post-hoc diagnostics (NEVER used in training!)
            sm = src_w["mask"]
            ps_ink_prec = float(src_w["ink"][sm & (pseudo_m == 2)].mean()) if (sm & (pseudo_m == 2)).any() else 0.0
            ps_bare_prec = float((~src_w["ink"])[sm & (pseudo_m == 1)].mean()) if (sm & (pseudo_m == 1)).any() else 0.0
            print(
                f"  Training [{arm_name:21s}] pseudo_px: bare={n_bare:,} (prec={ps_bare_prec:.3f}), ink={n_ink:,} (prec={ps_ink_prec:.3f})",
                flush=True,
            )

            init(seed)
            rng = np.random.default_rng(seed + 101)
            model = ResUNet384Seg(bot_w=320, attn_layers=3).to(device)
            model.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True))
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

            model.train()
            t0 = time.monotonic()
            for step in range(1, steps + 1):
                # 50% donor replay (4 crops) + 50% target-scroll pseudo-labels (4 crops)
                x_don, y_don = sample_batch_384(donor_tr, 4, rng, device, augment=True, bare_frac=0.25)
                x_ps, y_ps = sample_pseudo_crop_384(src_ct, pseudo_m, 4, rng, device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss_don = central320_bce_dice(model(x_don), y_don)
                    loss_ps = central320_bce_dice(model(x_ps), y_ps)
                    loss = 0.5 * loss_don + 0.5 * loss_ps
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if step % 100 == 0 or step == steps:
                    print(f"    step {step:3d}/{steps} loss_don={loss_don.item():.3f} loss_ps={loss_ps.item():.3f} [{time.monotonic()-t0:.0f}s]", flush=True)

            model.eval()
            tgt_ct_eval = tgt_w["ct"][::-1].copy() if is_rev_arm else tgt_w["ct"]
            lg_f = infer_seamless_384(model, tgt_ct_eval, stride=96, batch_size=8, tta=4, device=device)
            lg_r = infer_seamless_384(model, tgt_ct_eval[::-1].copy(), stride=128, batch_size=8, tta=1, device=device)
            prob_f = sigmoid_np(lg_f)
            prob_r = sigmoid_np(lg_r)

            # Also check PHerc0841 retention (non-rev arms)
            ap841 = auc841 = None
            if not is_rev_arm:
                p8, t8 = [], []
                for it in eval_841:
                    l8 = infer_seamless_384(model, it["ct"], stride=128, batch_size=8, tta=2, device=device)
                    mm = it["mask"] > 0
                    p8.append(l8[mm]); t8.append(it["mask"][mm] == 2)
                p8, t8 = np.concatenate(p8), np.concatenate(t8)
                ap841, auc841 = float(average_precision_score(t8, p8)), float(roc_auc_score(t8, p8))

            ap_t = float(average_precision_score(ink_t[m_t], prob_f[m_t]))
            auc_t = float(roc_auc_score(ink_t[m_t], prob_f[m_t]))
            rev_auc_t = float(roc_auc_score(ink_t[m_t], prob_r[m_t]))
            bare_t = float(prob_f[m_t & (~ink_t)].mean())
            fold_res[arm_name] = {
                "pseudo_n_bare": n_bare,
                "pseudo_n_ink": n_ink,
                "pseudo_ink_prec_diag": ps_ink_prec,
                "pseudo_bare_prec_diag": ps_bare_prec,
                "tgt_ap": ap_t,
                "tgt_auc": auc_t,
                "tgt_rev_auc": rev_auc_t,
                "tgt_bare_p": bare_t,
                "delta_ap_vs_base": ap_t - fold_res["baseline"]["tgt_ap"],
                "delta_auc_vs_base": auc_t - fold_res["baseline"]["tgt_auc"],
                "PHerc0841_ap": ap841,
                "PHerc0841_auc": auc841,
            }
            np.save(OUT / f"{fold_name}_{arm_name}_prob.npy", prob_f.astype(np.float16))
            print(
                f"  RESULT [{arm_name:21s}] {tgt_w['name']} AP={ap_t:.3f} ({ap_t - fold_res['baseline']['tgt_ap']:+.4f}) "
                f"AUC={auc_t:.3f} ({auc_t - fold_res['baseline']['tgt_auc']:+.4f}) rev={rev_auc_t:.2f} bare={bare_t:.2f}"
                + (f" | 0841={ap841:.3f}/{auc841:.3f}" if ap841 is not None else ""),
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

        part2["folds"][fold_name] = fold_res
    return part2


def save_h2_visual(w58, eval_maps, part1, part2, suite_name):
    """Save crisp side-by-side visual of Hypothesis (2) Greek-prior refinement & cross-winding adaptation on unseen w058."""
    m = w58["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 380), min(m.shape[0], cy + 380)
    x0, x1 = max(0, cx - 950), min(m.shape[1], cx + 950)

    base_p = eval_maps["resunet384_scratch"]["w058_fwd"]
    arg_p = eval_maps["argus-v3"]["w058_fwd"]
    rows = [
        ("Ground-Truth Ink (unseen PHerc. 1447 w058)", w58["ink"][y0:y1, x0:x1].astype(float), "gray"),
        ("Reference: argus-v3 (zero-shot)", arg_p[y0:y1, x0:x1], "magma"),
        (f"Baseline: Zero-Shot ResUNet384 (AP={part2['folds']['w060_to_w058']['baseline']['tgt_ap']:.3f}, AUC={part2['folds']['w060_to_w058']['baseline']['tgt_auc']:.3f})", base_p[y0:y1, x0:x1], "magma"),
    ]
    for arm, label in (("raw_conf_selftrain", "Control: Raw-Conf Self-Train (w060->w058, NO Greek prior)"), ("greek_prior_selftrain", f"Hypothesis (2): Greek-Prior Self-Train (w060->w058, LetterSeg {suite_name})")):
        fp = OUT / f"w060_to_w058_{arm}_prob.npy"
        if fp.exists():
            pm = np.load(fp).astype(np.float32)
            r = part2["folds"]["w060_to_w058"][arm]
            rows.append((f"{label} | AP={r['tgt_ap']:.3f} ({r['delta_ap_vs_base']:+.3f}) AUC={r['tgt_auc']:.3f} bare={r['tgt_bare_p']:.2f}", pm[y0:y1, x0:x1], "magma"))

    fig, axes = plt.subplots(len(rows), 1, figsize=(15, 3.6 * len(rows)), dpi=130, facecolor="white")
    for ax, (title, img, cm) in zip(axes, rows):
        ax.imshow(img, cmap=cm, vmin=0, vmax=1)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    out_png = OUT / f"w058_h2_greek_prior_{suite_name}.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    ART_FIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_png, ART_FIG / out_png.name)
    print(f"Saved visual comparison: {ART_FIG / out_png.name}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suites", default="v1,v3_long,v4")
    parser.add_argument("--part2-suite", default="auto", help="LetterSeg suite for Part 2 self-training (auto picks v4 > v3_long > v1)")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--skip-part2", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    t0 = time.monotonic()

    w58 = load_pherc1447_locked("w058")
    w60 = load_pherc1447_locked("w060")
    ls_suites = load_letterseg_suites(device=device)
    req_suites = [s.strip() for s in args.suites.split(",") if s.strip() in ls_suites]
    print(f"Running Hypothesis (2) experiment with LetterSeg suites: {req_suites}", flush=True)

    part1, eval_maps, saved_ls_maps = run_part1_test_time_refinement(w58, w60, ls_suites, req_suites, device=device)

    part2 = None
    if not args.skip_part2:
        p2_suite = args.part2_suite
        if p2_suite == "auto":
            for cand in ("v4", "v3_long", "v1"):
                if cand in req_suites:
                    p2_suite = cand
                    break
        eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
        part2 = run_part2_cross_winding_selftrain(w58, w60, eval_841, eval_maps, saved_ls_maps, p2_suite, steps=args.steps, lr=args.lr, device=device)
        save_h2_visual(w58, eval_maps, part1, part2, p2_suite)

    out_json = {"part1_test_time_refinement": part1, "part2_cross_winding_selftrain": part2, "elapsed_sec": time.monotonic() - t0}
    write_json(OUT / "h2_results.json", out_json)
    print(f"\nFinished Hypothesis (2) experiment in {time.monotonic() - t0:.1f}s -> {OUT / 'h2_results.json'}", flush=True)


if __name__ == "__main__":
    main()
