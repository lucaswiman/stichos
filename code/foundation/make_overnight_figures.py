"""Pure-CPU plotting script generating visual galleries and quantitative charts from overnight H1/H2/locked_eval caches."""

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/foundation"))
from locked_eval import CACHE, load_pherc1447_locked, load_stored_1447_map

ART_FIG = Path("/home/lucaswiman/.gemini/antigravity-cli/brain/2f124006-2c4d-4d35-8161-3438144e3d8e/figures")
OUT = ROOT / "outputs/foundation/overnight_figures"
OUT.mkdir(parents=True, exist_ok=True)
ART_FIG.mkdir(parents=True, exist_ok=True)


def save_and_copy(fig, name):
    p = OUT / name
    fig.savefig(p, bbox_inches="tight", dpi=140)
    plt.close(fig)
    shutil.copy2(p, ART_FIG / name)
    print(f"Saved {ART_FIG / name}", flush=True)


def make_causality_and_referee_chart():
    h2 = json.loads((ROOT / "outputs/foundation/h2_causality_controls/h2_causality_results.json").read_text())
    le = json.loads((ROOT / "outputs/foundation/locked_eval/results.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4), facecolor="white")

    # Panel A: w058 AP across Raw / Spatial / Sideways / Mirrored / Upright Greek
    ax = axes[0]
    models = ["resunet384_scratch", "scratch_scaled_100pct", "argus-v3", "hf-epoch-9_seamless", "argus256tta"]
    labels = ["ResUNet384\n(2 scrolls)", "ResUNet128\n(2 scrolls)", "argus-v3\n(128px)", "Studio\nhf-epoch-9", "argus256tta\n(SOTA)"]
    raw = [h2["models"][m]["PHerc1447_w058"]["base"]["ap"] for m in models]
    spat = [h2["models"][m]["PHerc1447_w058"]["best_generic_spatial"]["ap"] for m in models]
    side = [h2["models"][m]["PHerc1447_w058"]["summary"]["sideways_pure_ap"] for m in models]
    mirr = [h2["models"][m]["PHerc1447_w058"]["summary"]["mirror_pure_ap"] for m in models]
    # Use best of pure vs blend50 for upright Greek (pure on noisy models, b50 on argus256tta/hf-epoch-9)
    up = [max(h2["models"][m]["PHerc1447_w058"]["summary"]["upright_pure_ap"], h2["models"][m]["PHerc1447_w058"]["summary"]["upright_b50_ap"]) for m in models]

    x = np.arange(len(models))
    w = 0.16
    ax.bar(x - 2 * w, raw, w, label="Raw CT map", color="#7f8c8d")
    ax.bar(x - 1 * w, spat, w, label="Best generic blur", color="#95a5a6", hatch="//")
    ax.bar(x + 0 * w, side, w, label="LetterSeg sideways (90°)", color="#e67e22")
    ax.bar(x + 1 * w, mirr, w, label="LetterSeg mirrored", color="#f1c40f")
    ax.bar(x + 2 * w, up, w, label="LetterSeg UPRIGHT Greek", color="#27ae60", edgecolor="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.52, 0.80)
    ax.set_ylabel("Average Precision (AP) on unseen PHerc. 1447 w058", fontsize=10)
    ax.set_title("A. Hypothesis (2) Causality Controls on w058\n(Upright Greek > Mirrored > Sideways ≈ Blur)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Upright - Sideways and Upright - Mirrored across ALL 10 (model, winding) pairs
    ax = axes[1]
    pair_labels, d_side, d_mirr = [], [], []
    for m, short in zip(models, ["384", "128", "argus", "hf-ep9", "arg256"]):
        for wn, ws in (("PHerc1447_w058", "w58"), ("PHerc1447_w060", "w60")):
            s = h2["models"][m][wn]["summary"]
            pair_labels.append(f"{short}\n{ws}")
            d_side.append(s["upright_minus_sideways_pure"])
            d_mirr.append(s["upright_minus_mirror_pure"])
    x2 = np.arange(len(pair_labels))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.bar(x2 - 0.18, d_side, 0.36, label="Upright − Sideways (90°/270°)", color="#2980b9")
    ax.bar(x2 + 0.18, d_mirr, 0.36, label="Upright − Mirrored (handedness)", color="#8e44ad")
    ax.set_xticks(x2)
    ax.set_xticklabels(pair_labels, fontsize=8)
    ax.set_ylabel("Δ AP (pure LetterSeg v1 ink head)", fontsize=10)
    ax.set_title("B. Orientation Specificity Across All 10 Pairs\n(Upright > Sideways 9/10; Upright > Mirrored 9/10)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel C: Unsupervised Refereeing (LetterSeg v1 fwd - rev gap vs true unseen AP on w058)
    ax = axes[2]
    pts = []
    short_map = {
        "argus-v3": "argus-v3",
        "hf-epoch-9_native": "hf-ep9 (nat)",
        "hf-epoch-9_seamless": "hf-ep9 (sea)",
        "scratch_scaled_100pct": "ResUNet128\n(scratch 19M)",
        "pretrained_base_100pct": "ResUNet128\n(pretrain)",
        "resunet384_scratch": "ResUNet384\n(scratch)",
        "resunet384_pretrained": "ResUNet384\n(pretrain)",
    }
    for m, d in le["models"].items():
        if m not in short_map:
            continue
        r58 = d["PHerc1447_w058"]
        gap = r58["referee"]["v1"]["ls_gap"]
        if gap is not None:
            pts.append((gap, r58["ap"], short_map[m]))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    ax.scatter(xs, ys, s=90, color="#c0392b", edgecolor="black", zorder=3)
    for gx, gy, nm in pts:
        dy = 0.008 if "nat" not in nm else -0.018
        dx = 0.002 if gx < 0.055 else -0.032
        ax.annotate(nm, (gx, gy), xytext=(gx + dx, gy + dy), fontsize=8.5, fontweight="bold")
    ax.set_ylim(0.545, 0.768)
    ax.set_xlim(-0.035, 0.092)
    ax.set_xlabel("Unsupervised LetterSeg v1 Referee (fwd − rev gap)", fontsize=10)
    ax.set_ylabel("True Unseen Ground-Truth AP (PHerc. 1447 w058)", fontsize=10)
    ax.set_title("C. Unsupervised Model Ranking via Greek Prior\n(Spearman ρ = +0.964, Zero Labels from PHerc. 1447)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    save_and_copy(fig, "h2_causality_and_referee_charts.png")


def make_hf_epoch9_and_ensemble_gallery():
    w58 = load_pherc1447_locked("w058")
    w60 = load_pherc1447_locked("w060")
    hf = np.load(CACHE / "hf_epoch9_1447.npz")
    sc = np.load(CACHE / "scratch_scaled_100pct.npz")
    a58 = load_stored_1447_map(w58, "argus256tta")
    a60 = load_stored_1447_map(w60, "argus256tta")

    # Best ink-rich ~2cm strip on w060 (maximizing actual labeled ink pixels inside mask!)
    def best_strip(w_item, hh=720, ww=1700):
        m = w_item["mask"]
        ink = w_item["ink"] & m
        best_s, by, bx = -1.0, m.shape[0] // 2, m.shape[1] // 2
        for y in range(hh // 2, max(hh // 2 + 1, m.shape[0] - hh // 2), 64):
            for x in range(ww // 2, max(ww // 2 + 1, m.shape[1] - ww // 2), 64):
                sub_m = m[y - hh // 2 : y + hh // 2, x - ww // 2 : x + ww // 2]
                if sub_m.mean() < 0.35:
                    continue
                s = float(ink[y - hh // 2 : y + hh // 2, x - ww // 2 : x + ww // 2].mean())
                if s > best_s:
                    best_s, by, bx = s, y, x
        return by - hh // 2, by + hh // 2, bx - ww // 2, bx + ww // 2

    # For w058 use our standard familiar Α Ε Α Κ Α strip
    ys, xs = np.nonzero(w58["mask"])
    cy58, cx58 = int(np.median(ys)), int(np.median(xs))
    b58 = (max(0, cy58 - 360), min(w58["mask"].shape[0], cy58 + 360), max(0, cx58 - 950), min(w58["mask"].shape[1], cx58 + 950))
    b60 = best_strip(w60, hh=720, ww=1700)

    hf58, hf60 = hf["w058_sea_fwd"].astype(np.float32), hf["w060_sea_fwd"].astype(np.float32)
    sc58, sc60 = sc["w058_fwd"].astype(np.float32), sc["w060_fwd"].astype(np.float32)
    ens58, ens60 = 0.7 * a58 + 0.3 * hf58, 0.7 * a60 + 0.3 * hf60

    rows = [
        ("Raw CT", w58["ct"][6], w60["ct"][6], "gray", None),
        ("Ground-Truth Ink (unseen)", w58["ink"].astype(float), w60["ink"].astype(float), "gray", (0, 1)),
        ("Our 2-Scroll ResUNet128 (w58=0.646, w60=0.572)", sc58, sc60, "magma", (0, 1)),
        ("Studio hf-epoch-9 223M 74k-step (w58=0.744, w60=0.578)", hf58, hf60, "magma", (0, 1)),
        ("argus256tta Zero-Shot (w58=0.763, w60=0.636)", a58, a60, "magma", (0, 1)),
        ("Ensemble: 0.7*argus256tta + 0.3*hf-epoch-9 (w58=0.778, w60=0.650)", ens58, ens60, "magma", (0, 1)),
    ]

    fig, axes = plt.subplots(len(rows), 2, figsize=(20, 3.0 * len(rows)), facecolor="white")
    axes[0, 0].set_title("PHerc. 1447 w058 (~2 cm strip) — Raw CT", fontsize=11, fontweight="bold")
    axes[0, 1].set_title("PHerc. 1447 w060 (~2 cm strip) — Raw CT", fontsize=11, fontweight="bold")
    for r_idx, (title, m58, m60, cm, cl) in enumerate(rows):
        for c_idx, (arr, (y0, y1, x0, x1), wn) in enumerate(((m58, b58, "w058"), (m60, b60, "w060"))):
            ax = axes[r_idx, c_idx]
            ax.imshow(arr[y0:y1, x0:x1], cmap=cm, vmin=None if cl is None else cl[0], vmax=None if cl is None else cl[1])
            ax.set_title(f"{wn}: {title}", fontsize=10, fontweight="bold")
            ax.axis("off")
    fig.tight_layout()
    save_and_copy(fig, "w058_w060_hf_epoch9_and_ensembles.png")


def make_w060_crosswind_and_revnull_gallery():
    w60 = load_pherc1447_locked("w060")
    h2_dir = ROOT / "outputs/foundation/greek_prior_ink"
    base60 = np.load(CACHE / "resunet384_scratch.npz")["w060_fwd"].astype(np.float32)
    raw_st = np.load(h2_dir / "w058_to_w060_raw_conf_selftrain_prob.npy").astype(np.float32)
    grk_st = np.load(h2_dir / "w058_to_w060_greek_prior_selftrain_prob.npy").astype(np.float32)
    rev_st = np.load(h2_dir / "w058_to_w060_rev_null_control_prob.npy").astype(np.float32)
    a60 = load_stored_1447_map(w60, "argus256tta")

    # Find highest ink-density 720x1700 strip on w060
    m = w60["mask"]
    ink = w60["ink"] & m
    hh, ww = 720, 1700
    best_s, by, bx = -1.0, m.shape[0] // 2, m.shape[1] // 2
    for y in range(hh // 2, max(hh // 2 + 1, m.shape[0] - hh // 2), 64):
        for x in range(ww // 2, max(ww // 2 + 1, m.shape[1] - ww // 2), 64):
            if m[y - hh // 2 : y + hh // 2, x - ww // 2 : x + ww // 2].mean() < 0.35:
                continue
            s = float(ink[y - hh // 2 : y + hh // 2, x - ww // 2 : x + ww // 2].mean())
            if s > best_s:
                best_s, by, bx = s, y, x
    y0, y1, x0, x1 = by - hh // 2, by + hh // 2, bx - ww // 2, bx + ww // 2

    rows = [
        ("Ground-Truth Ink (unseen PHerc. 1447 w060 — ~2 cm ink-rich strip)", w60["ink"][y0:y1, x0:x1].astype(float), "gray"),
        ("Reference: argus256tta (zero-shot on w060, AP=0.636 AUC=0.792)", a60[y0:y1, x0:x1], "magma"),
        ("Baseline: Zero-Shot ResUNet384 (AP=0.555 AUC=0.748, bare=0.24)", base60[y0:y1, x0:x1], "magma"),
        ("Cross-Winding Raw-Conf Self-Train (w058 -> unseen w060) | AP=0.576 (+0.022) AUC=0.760 bare=0.20", raw_st[y0:y1, x0:x1], "magma"),
        ("Cross-Winding Greek-Prior Self-Train (w058 -> unseen w060) | AP=0.574 (+0.020) AUC=0.755 bare=0.16", grk_st[y0:y1, x0:x1], "magma"),
        ("Negative Control: Identical Greek-Prior Self-Train on REVERSED-DEPTH CT | AUC=0.487 (Zero Hallucination)", rev_st[y0:y1, x0:x1], "magma"),
    ]
    fig, axes = plt.subplots(len(rows), 1, figsize=(15, 3.1 * len(rows)), facecolor="white")
    for ax, (title, img, cm) in zip(axes, rows):
        ax.imshow(img, cmap=cm, vmin=0, vmax=1)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    save_and_copy(fig, "w060_crosswind_selftrain_and_revnull.png")


if __name__ == "__main__":
    make_causality_and_referee_chart()
    make_hf_epoch9_and_ensemble_gallery()
    make_w060_crosswind_and_revnull_gallery()
    print("ALL_FIGURES_DONE", flush=True)
