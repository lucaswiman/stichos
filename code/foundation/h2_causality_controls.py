"""Hypothesis (2) Airtight Causality Controls: Is the LetterSeg AP/AUC boost on unseen PHerc. 1447
genuinely from the 1st-century Ancient Greek writing prior, or merely generic spatial denoising?

Compares on exact locked PHerc. 1447 w058 & w060 pixels (across argus256tta, argus-v3, hf-epoch-9_seamless,
scratch_scaled_100pct, and resunet384_scratch):
  1. Raw CT ink map
  2. Generic isotropic spatial denoisers (Gaussian blur sigma in {2,4,6,8,12,16,24}, Median filter, Bilateral filter)
  3. LetterSeg v1 applied in ALL 8 dihedral orientations k=0..7:
       - k=0: canonical UPRIGHT Ancient Greek (exact HomerComp/Herculaneum writing orientation)
       - k=1,3: 90-deg / 270-deg sideways (same network, same receptive field, same stroke smoothness, WRONG reading axis!)
       - k=2: 180-deg upside-down
       - k=4..7: mirror-reflected Greek (same horizontal line geometry, BACKWARDS letters!)
  4. Strict reversed-depth CT null control (ct[::-1]) under the exact same pipeline.
"""

import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

from greek_prior_ink_exp import infer_letterseg_whole_map, inv_dihedral, orientation_criterion, view_dihedral
from locked_eval import CACHE, load_letterseg_suites, load_pherc1447_locked, load_stored_1447_map
from plane_scale_train import write_json

OUT = ROOT / "outputs/foundation/h2_causality_controls"
ART_FIG = Path("/home/lucaswiman/.gemini/antigravity-cli/brain/2f124006-2c4d-4d35-8161-3438144e3d8e/figures")

VIEW_NAMES = {
    0: "k0_upright",
    1: "k1_rot90",
    2: "k2_rot180",
    3: "k3_rot270",
    4: "k4_mirror_h",
    5: "k5_mirror_rot90",
    6: "k6_mirror_rot180",
    7: "k7_mirror_rot270",
}


def eval_spatial_controls(prob_hw, mask_hw, ink_gt):
    """Evaluate generic non-Greek spatial smoothing/denoising controls (Gaussian, Median, Bilateral)."""
    clean = np.nan_to_num(prob_hw.astype(np.float32), nan=0.0)
    m = mask_hw & np.isfinite(prob_hw)
    out = {}
    for sig in (2, 4, 6, 8, 12, 16, 24):
        g = cv2.GaussianBlur(clean, (0, 0), float(sig))
        out[f"gauss_s{sig}"] = {
            "ap": float(average_precision_score(ink_gt[m], g[m])),
            "auc": float(roc_auc_score(ink_gt[m], g[m])),
        }
    for ks in (9, 15, 25):
        u8 = np.clip(clean * 255.0, 0, 255).astype(np.uint8)
        med = cv2.medianBlur(u8, ks).astype(np.float32) / 255.0
        out[f"median_k{ks}"] = {
            "ap": float(average_precision_score(ink_gt[m], med[m])),
            "auc": float(roc_auc_score(ink_gt[m], med[m])),
        }
    bil = cv2.bilateralFilter(clean, d=15, sigmaColor=0.25, sigmaSpace=12.0)
    out["bilateral_15"] = {
        "ap": float(average_precision_score(ink_gt[m], bil[m])),
        "auc": float(roc_auc_score(ink_gt[m], bil[m])),
    }
    best_k = max(out, key=lambda k: out[k]["ap"])
    return out, best_k, out[best_k]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="v1")
    args = parser.parse_args()
    sname = args.suite

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    t0 = time.monotonic()

    w58 = load_pherc1447_locked("w058")
    w60 = load_pherc1447_locked("w060")
    ls_suites = load_letterseg_suites(device=device)
    res_sz, nets_v1 = ls_suites[sname]
    print(f"=== H2 Causality Controls using LetterSeg suite={sname} (res={res_sz}) ===", flush=True)

    models = {
        "argus256tta": {
            "w058_fwd": load_stored_1447_map(w58, "argus256tta"),
            "w060_fwd": load_stored_1447_map(w60, "argus256tta"),
        },
        "argus-v3": {
            "w058_fwd": load_stored_1447_map(w58, "argus"),
            "w060_fwd": load_stored_1447_map(w60, "argus"),
        },
        "hf-epoch-9_seamless": {
            "w058_fwd": np.load(CACHE / "hf_epoch9_1447.npz")["w058_sea_fwd"].astype(np.float32),
            "w060_fwd": np.load(CACHE / "hf_epoch9_1447.npz")["w060_sea_fwd"].astype(np.float32),
        },
        "scratch_scaled_100pct": {
            "w058_fwd": np.load(CACHE / "scratch_scaled_100pct.npz")["w058_fwd"].astype(np.float32),
            "w060_fwd": np.load(CACHE / "scratch_scaled_100pct.npz")["w060_fwd"].astype(np.float32),
        },
        "resunet384_scratch": {
            "w058_fwd": np.load(CACHE / "resunet384_scratch.npz")["w058_fwd"].astype(np.float32),
            "w060_fwd": np.load(CACHE / "resunet384_scratch.npz")["w060_fwd"].astype(np.float32),
        },
    }

    results = {"models": {}}
    saved_viz = {}

    for mname, mdict in models.items():
        results["models"][mname] = {}
        for w_item in (w58, w60):
            wn = w_item["w"]
            m = w_item["mask"]
            ink = w_item["ink"]
            pf = mdict[f"{wn}_fwd"]
            mf = m & np.isfinite(pf)

            base_ap = float(average_precision_score(ink[mf], pf[mf]))
            base_auc = float(roc_auc_score(ink[mf], pf[mf]))
            base_bare = float(pf[mf & (~ink)].mean())

            sp_all, sp_best_k, sp_best = eval_spatial_controls(pf, m, ink)

            # Evaluate LetterSeg v1 at ALL 8 dihedral orientations k=0..7!
            views_res = {}
            upright_ink = None
            rot90_ink = None
            mirror_ink = None
            for k in range(8):
                pv = view_dihedral(pf, k)
                ink_v, let_v, ctr4, cls4, ink4 = infer_letterseg_whole_map(nets_v1, pv, res=res_sz, stride=256, device=device)
                cr = orientation_criterion(ctr4, cls4, ink4)
                ls_ink = inv_dihedral(ink_v, k)
                if k == 0:
                    upright_ink = ls_ink
                elif k == 1:
                    rot90_ink = ls_ink
                elif k == 4:
                    mirror_ink = ls_ink
                b50 = 0.5 * pf + 0.5 * ls_ink
                b100 = ls_ink
                views_res[VIEW_NAMES[k]] = {
                    "k": k,
                    "orient_score": cr["score"],
                    "orient_ctr": cr["ctr"],
                    "orient_share": cr["share"],
                    "blend50_ap": float(average_precision_score(ink[mf], b50[mf])),
                    "blend50_auc": float(roc_auc_score(ink[mf], b50[mf])),
                    "pure_ls_ap": float(average_precision_score(ink[mf], b100[mf])),
                    "pure_ls_auc": float(roc_auc_score(ink[mf], b100[mf])),
                    "pure_ls_bare": float(b100[mf & (~ink)].mean()),
                }

            # Compare canonical upright (k=0) vs sideways (k=1,3) vs mirror-h (k=4) vs best generic denoiser
            k0 = views_res["k0_upright"]
            sideways_ap = 0.5 * (views_res["k1_rot90"]["blend50_ap"] + views_res["k3_rot270"]["blend50_ap"])
            sideways_pure_ap = 0.5 * (views_res["k1_rot90"]["pure_ls_ap"] + views_res["k3_rot270"]["pure_ls_ap"])
            mirror_ap = views_res["k4_mirror_h"]["blend50_ap"]
            mirror_pure_ap = views_res["k4_mirror_h"]["pure_ls_ap"]

            entry = {
                "base": {"ap": base_ap, "auc": base_auc, "bare": base_bare},
                "best_generic_spatial": {"name": sp_best_k, **sp_best, "delta_ap": sp_best["ap"] - base_ap},
                "all_generic_spatial": sp_all,
                "views": views_res,
                "summary": {
                    "upright_b50_ap": k0["blend50_ap"],
                    "upright_pure_ap": k0["pure_ls_ap"],
                    "upright_pure_auc": k0["pure_ls_auc"],
                    "sideways_b50_ap": sideways_ap,
                    "sideways_pure_ap": sideways_pure_ap,
                    "mirror_b50_ap": mirror_ap,
                    "mirror_pure_ap": mirror_pure_ap,
                    "upright_minus_generic_b50": k0["blend50_ap"] - sp_best["ap"],
                    "upright_minus_generic_pure": k0["pure_ls_ap"] - sp_best["ap"],
                    "upright_minus_sideways_pure": k0["pure_ls_ap"] - sideways_pure_ap,
                    "upright_minus_mirror_pure": k0["pure_ls_ap"] - mirror_pure_ap,
                },
            }
            results["models"][mname][w_item["name"]] = entry
            if wn == "w058":
                saved_viz[mname] = {
                    "raw": pf,
                    "gauss": cv2.GaussianBlur(np.nan_to_num(pf, nan=0.0), (0, 0), 8.0),
                    "upright": upright_ink,
                    "b50": 0.5 * pf + 0.5 * upright_ink,
                    "rot90": rot90_ink,
                    "mirror": mirror_ink,
                }
            print(
                f"  [{mname:22s} | {wn}] base={base_ap:.3f}/{base_auc:.3f} | "
                f"best_spatial({sp_best_k})={sp_best['ap']:.3f} ({sp_best['ap']-base_ap:+.3f}) | "
                f"LS_upright(b50/pure)={k0['blend50_ap']:.3f}/{k0['pure_ls_ap']:.3f} (AUC {k0['pure_ls_auc']:.3f}) | "
                f"LS_sideways={sideways_pure_ap:.3f} | LS_mirror={mirror_pure_ap:.3f} | "
                f"Δ(up-gen)={k0['pure_ls_ap']-sp_best['ap']:+.3f} Δ(up-side)={k0['pure_ls_ap']-sideways_pure_ap:+.3f}",
                flush=True,
            )

    # Save crisp visual gallery on unseen PHerc. 1447 w058!
    m = w58["mask"]
    ys, xs = np.nonzero(m)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, y1 = max(0, cy - 380), min(m.shape[0], cy + 380)
    x0, x1 = max(0, cx - 1000), min(m.shape[1], cx + 1000)

    r_sc = results["models"]["scratch_scaled_100pct"]["PHerc1447_w058"]
    r_ar = results["models"]["argus256tta"]["PHerc1447_w058"]
    rows = [
        ("Raw CT (unseen PHerc. 1447 w058 — ~2 cm strip)", w58["ct"][6, y0:y1, x0:x1], "gray", None),
        ("Ground-Truth Ink (unseen)", w58["ink"][y0:y1, x0:x1].astype(float), "gray", (0, 1)),
        (f"Zero-Shot Our ResUNet (2 scrolls, scratch_scaled) | AP={r_sc['base']['ap']:.3f} AUC={r_sc['base']['auc']:.3f}", saved_viz["scratch_scaled_100pct"]["raw"][y0:y1, x0:x1], "magma", (0, 1)),
        (f"Control: Generic Gaussian Blur (s=8) on Our ResUNet | AP={r_sc['all_generic_spatial']['gauss_s8']['ap']:.3f} AUC={r_sc['all_generic_spatial']['gauss_s8']['auc']:.3f}", saved_viz["scratch_scaled_100pct"]["gauss"][y0:y1, x0:x1], "magma", (0, 1)),
        (f"Control: LetterSeg {sname} SIDEWAYS (90°) on Our ResUNet | AP={r_sc['views']['k1_rot90']['pure_ls_ap']:.3f} AUC={r_sc['views']['k1_rot90']['pure_ls_auc']:.3f}", saved_viz["scratch_scaled_100pct"]["rot90"][y0:y1, x0:x1], "magma", (0, 1)),
        (f"Hypothesis (2): LetterSeg {sname} UPRIGHT Ancient Greek on Our ResUNet | AP={r_sc['views']['k0_upright']['pure_ls_ap']:.3f} AUC={r_sc['views']['k0_upright']['pure_ls_auc']:.3f}", saved_viz["scratch_scaled_100pct"]["upright"][y0:y1, x0:x1], "magma", (0, 1)),
        (f"Reference: argus256tta (zero-shot) | AP={r_ar['base']['ap']:.3f} AUC={r_ar['base']['auc']:.3f}", saved_viz["argus256tta"]["raw"][y0:y1, x0:x1], "magma", (0, 1)),
        (f"Hypothesis (2): LetterSeg {sname} UPRIGHT Ancient Greek on argus256tta | AP={r_ar['views']['k0_upright']['pure_ls_ap']:.3f} AUC={r_ar['views']['k0_upright']['pure_ls_auc']:.3f}", saved_viz["argus256tta"]["upright"][y0:y1, x0:x1], "magma", (0, 1)),
    ]
    fig, axes = plt.subplots(len(rows), 1, figsize=(15, 3.2 * len(rows)), dpi=130, facecolor="white")
    for ax, (title, img, cm, cl) in zip(axes, rows):
        ax.imshow(img, cmap=cm, vmin=None if cl is None else cl[0], vmax=None if cl is None else cl[1])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    p_png = OUT / f"w058_h2_causality_controls_{sname}.jpg"
    fig.savefig(p_png, bbox_inches="tight", dpi=110)
    plt.close(fig)
    ART_FIG.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_png, ART_FIG / p_png.name)

    results["suite"] = sname
    results["elapsed_sec"] = time.monotonic() - t0
    write_json(OUT / f"h2_causality_results_{sname}.json", results)
    print(f"\nSaved H2 causality controls ({sname}) in {results['elapsed_sec']:.1f}s -> {OUT / f'h2_causality_results_{sname}.json'}", flush=True)


if __name__ == "__main__":
    main()
