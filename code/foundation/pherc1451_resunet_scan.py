"""Unread-scroll dry run (#3): Zero-shot ResUNetAttn depth + calibration scan on PHerc. 1451, refereed by LetterSeg."""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

import a1447_lib as LIB
from dinovol_resunet_exp import OUT as MODEL_DIR, ResUNetAttn
from plane_scale_train import write_json
from wide_dense_adapt import load_pherc1447_winding, prepare_tile_inputs_16

SC = ROOT / "data/pherc1451_scan"
ARGUS_DIR = ROOT / "outputs/depthscan"
OUT = ROOT / "outputs/foundation/pherc1451_dryrun"
UNITS = ("w1451_11", "t3h_00", "t3yb_12")


@torch.inference_mode()
def mirror_lscore(net, frame_1024, nshuf=4):
    """Mirror-invariant LetterSeg score: average of original and left-right reflected 1 cm frame."""
    s1 = LIB.lscore(net, frame_1024, nshuf=nshuf)
    s2 = LIB.lscore(net, frame_1024.flip(1), nshuf=nshuf)
    return 0.5 * (s1 + s2)


@torch.inference_mode()
def infer_resunet_fast(model, ct_16hw, valid_mask, q10, iqr, stride=96, batch_size=64, gain=1.0, bias=0.0, device="cuda"):
    """Fast sliding-window central-96 inference of ResUNetAttn on a large surface (only valid tiles!)."""
    model.eval()
    _, h, w = ct_16hw.shape
    pad = 16
    ct_pad = np.pad(ct_16hw, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    v_pad = np.pad(valid_mask, ((pad, pad), (pad, pad)), mode="constant", constant_values=False)
    hp, wp = ct_pad.shape[1], ct_pad.shape[2]

    ys = list(range(0, max(1, hp - 128 + 1), stride))
    if ys[-1] + 128 < hp:
        ys.append(hp - 128)
    xs = list(range(0, max(1, wp - 128 + 1), stride))
    if xs[-1] + 128 < wp:
        xs.append(wp - 128)

    coords = [(y, x) for y in ys for x in xs if v_pad[y + 16 : y + 112, x + 16 : x + 112].any()]

    # Smooth window focused on the central 112x112 region (zeroing outer 8px border)
    win = np.zeros(128, dtype=np.float32)
    win[8:120] = np.hanning(112).astype(np.float32) + 1e-3
    win2d = torch.from_numpy(np.outer(win, win)).to(device)
    acc = torch.zeros((hp, wp), device=device, dtype=torch.float32)
    wgt = torch.zeros((hp, wp), device=device, dtype=torch.float32)

    for i in range(0, len(coords), batch_size):
        bc = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 128, x : x + 128] for y, x in bc]).astype(np.float32)
        t = torch.from_numpy(arr).to(device)
        if gain != 1.0 or bias != 0.0:
            t = (t * gain + bias).clamp(0.0, 255.0)
        x_in = prepare_tile_inputs_16(t, q10, iqr)
        with torch.autocast("cuda", torch.bfloat16):
            pr = torch.sigmoid(model(x_in)).float()
        for (y, x), p_ in zip(bc, pr, strict=True):
            acc[y : y + 128, x : x + 128] += p_ * win2d
            wgt[y : y + 128, x : x + 128] += win2d

    prob = (acc / wgt.clamp_min(1e-6))[pad : pad + h, pad : pad + w]
    prob = prob * torch.from_numpy(valid_mask).to(device).float()
    return prob.cpu().numpy()


def score_map_letterseg(prob_hw, valid_hw, frames, nets, nshuf=4):
    """Score all 1 cm frames with mirror-invariant LetterSeg foldA and foldB."""
    Tm = torch.from_numpy(prob_hw).cuda().float()
    a = np.array([mirror_lscore(nets["foldA"], Tm[y : y + 1024, x : x + 1024], nshuf=nshuf) for y, x in frames])
    b = np.array([mirror_lscore(nets["foldB"], Tm[y : y + 1024, x : x + 1024], nshuf=nshuf) for y, x in frames])
    avg = 0.5 * (a + b)
    return {
        "ink_share": float((prob_hw[valid_hw] > 0.5).mean()),
        "mean_prob": float(prob_hw[valid_hw].mean()),
        "lsA_mean": float(a.mean()),
        "lsB_mean": float(b.mean()),
        "ls_mean": float(avg.mean()),
        "lsA_max": float(a.max()),
        "ls_max": float(avg.max()),
        "frac_ge_010": float((avg >= 0.10).mean()),
        "frac_ge_015": float((avg >= 0.15).mean()),
        "best_frame_idx": int(np.argmax(avg)),
        "lsA_frames": a.tolist(),
        "lsB_frames": b.tolist(),
    }


def run_positive_control_1447(model, nets):
    """Verify LetterSeg cleanly separates forward vs reversed depth for ResUNetAttn on unseen PHerc1447."""
    print("\n=== STEP 1: POSITIVE CONTROL ON UNSEEN PHerc. 1447 (w058 & w060) ===", flush=True)
    ctrl = {}
    sample_w058 = None
    for w in ("w058", "w060"):
        item = load_pherc1447_winding(w)
        ct = item["ct"]
        h, ww = ct.shape[1], ct.shape[2]
        valid = np.ones((h, ww), dtype=bool)
        # 1 cm frames (1024x1024) overlapping the certainty mask (>=30% inside certainty mask)
        frames = [
            (y, x)
            for y in range(0, h - 1023, 384)
            for x in range(0, ww - 1023, 384)
            if item["mask"][y : y + 1024, x : x + 1024].mean() >= 0.30
        ]
        p_fwd = infer_resunet_fast(model, ct, valid, item["q10"], item["iqr"], stride=96)
        p_rev = infer_resunet_fast(model, ct[::-1].copy(), valid, item["q10"], item["iqr"], stride=96)
        s_fwd = score_map_letterseg(p_fwd, item["mask"], frames, nets)
        s_rev = score_map_letterseg(p_rev, item["mask"], frames, nets)
        diff = np.array(s_fwd["lsA_frames"]) - np.array(s_rev["lsA_frames"])
        ctrl[w] = {
            "n_frames": len(frames),
            "fwd": s_fwd,
            "rev": s_rev,
            "fwd_minus_rev_mean": float(diff.mean()),
            "fwd_gt_rev_frac": float((diff > 0).mean()),
        }
        print(
            f"  1447_{w} ({len(frames)} frames) | FWD: ls={s_fwd['ls_mean']:+.3f} (max={s_fwd['ls_max']:+.3f}, >=0.10={s_fwd['frac_ge_010']:.0%}, ink={s_fwd['ink_share']:.3f}) "
            f"| REV null: ls={s_rev['ls_mean']:+.3f} (max={s_rev['ls_max']:+.3f}, ink={s_rev['ink_share']:.3f}) | fwd>rev: {ctrl[w]['fwd_gt_rev_frac']:.0%}",
            flush=True,
        )
        if w == "w058":
            bf = frames[s_fwd["best_frame_idx"]]
            sample_w058 = {
                "ct": ct[6, bf[0] : bf[0] + 1024, bf[1] : bf[1] + 1024],
                "fwd": p_fwd[bf[0] : bf[0] + 1024, bf[1] : bf[1] + 1024],
                "rev": p_rev[bf[0] : bf[0] + 1024, bf[1] : bf[1] + 1024],
                "gt": item["ink"][bf[0] : bf[0] + 1024, bf[1] : bf[1] + 1024].astype(np.float32),
                "ls_fwd": float(0.5 * (s_fwd["lsA_frames"][s_fwd["best_frame_idx"]] + s_fwd["lsB_frames"][s_fwd["best_frame_idx"]])),
                "ls_rev": float(0.5 * (s_rev["lsA_frames"][s_fwd["best_frame_idx"]] + s_rev["lsB_frames"][s_fwd["best_frame_idx"]])),
            }
    return ctrl, sample_w058


def run_pherc1451_unit(unit, model, nets):
    """Run full depth scan (both up & down orders) + low-DOF calibration sweep on one PHerc1451 surface."""
    print(f"\n=== STEP 2: PHerc. 1451 SURFACE {unit} ===", flush=True)
    slab = np.load(SC / f"{unit}_slab.npy", mmap_mode="r")
    valid = np.load(SC / f"{unit}_valid.npy")
    off = json.loads((SC / f"{unit}_offsets.json").read_text())
    i0s, kc = off["i0"], off["k_centre"]
    h, w = valid.shape
    frames = [
        (y, x)
        for y in range(0, h - 1023, 512)
        for x in range(0, w - 1023, 512)
        if valid[y : y + 1024, x : x + 1024].mean() >= 0.90
    ]
    # Surface-level robust CT anchor from central 16 slices
    mid_k = slab.shape[0] // 2
    sub = slab[mid_k - 8 : mid_k + 8, ::4, ::4][:, valid[::4, ::4]].astype(np.float32)
    q10, q90 = np.quantile(sub, [0.10, 0.90])
    iqr = max(float(q90 - q10), 15.0)
    print(f"  {unit}: shape={slab.shape}, valid={valid.sum()*9.6e-4**2:.1f} cm2, frames={len(frames)}, depths={len(i0s)}, q10={q10:.1f}, iqr={iqr:.1f}", flush=True)

    # Compute CT mean intensity at each offset center for alignment plotting
    ct_profile = [float(slab[i0 + 7 : i0 + 9, ::8, ::8][:, valid[::8, ::8]].mean()) for i0 in i0s]

    per = {"up": [], "down": []}
    best_peak = {"score": -999.0}
    t0 = time.monotonic()

    for j, i0 in enumerate(i0s):
        ct16 = np.ascontiguousarray(slab[i0 : i0 + 16])
        um = kc[j] * 9.6
        for order in ("up", "down"):
            inp = ct16 if order == "up" else ct16[::-1].copy()
            prob = infer_resunet_fast(model, inp, valid, q10, iqr, stride=96)
            sc = score_map_letterseg(prob, valid, frames, nets)
            sc["offset_um"] = float(um)
            sc["i0"] = int(i0)
            per[order].append(sc)
            if sc["ls_max"] > best_peak["score"]:
                bi = sc["best_frame_idx"]
                fy, fx = frames[bi]
                best_peak = {
                    "score": sc["ls_max"],
                    "mean_score": sc["ls_mean"],
                    "order": order,
                    "offset_um": float(um),
                    "j": j,
                    "i0": int(i0),
                    "frame_yx": (fy, fx),
                    "frame_idx": bi,
                }
        up_r, dn_r = per["up"][-1], per["down"][-1]
        print(
            f"  [{unit}] {j+1:2d}/{len(i0s)} ({um:+5.0f} um) | "
            f"UP: ls={up_r['ls_mean']:+.3f} (max={up_r['ls_max']:+.3f}, ink={up_r['ink_share']:.3f}) | "
            f"DN: ls={dn_r['ls_mean']:+.3f} (max={dn_r['ls_max']:+.3f}, ink={dn_r['ink_share']:.3f}) | {time.monotonic()-t0:.0f}s",
            flush=True,
        )

    # Extract full visual crops (CT, ResUNet up, ResUNet down, argus up/down) for the highest-scoring 1 cm frame
    j_b = best_peak["j"]
    i0_b = best_peak["i0"]
    fy, fx = best_peak["frame_yx"]
    ct_b = np.ascontiguousarray(slab[i0_b : i0_b + 16])
    p_up_b = infer_resunet_fast(model, ct_b, valid, q10, iqr, stride=64)
    p_dn_b = infer_resunet_fast(model, ct_b[::-1].copy(), valid, q10, iqr, stride=64)
    arg_up = np.load(SC / f"{unit}_maps_up.npy", mmap_mode="r")[j_b, fy : fy + 1024, fx : fx + 1024].astype(np.float32) / 255.0
    arg_dn = np.load(SC / f"{unit}_maps_down.npy", mmap_mode="r")[j_b, fy : fy + 1024, fx : fx + 1024].astype(np.float32) / 255.0
    best_crops = {
        "ct": ct_b[7, fy : fy + 1024, fx : fx + 1024],
        "up": p_up_b[fy : fy + 1024, fx : fx + 1024],
        "down": p_dn_b[fy : fy + 1024, fx : fx + 1024],
        "argus": arg_up if best_peak["order"] == "up" else arg_dn,
        "meta": best_peak,
    }

    # Step 3: Low-DOF photometric calibration sweep around k=0 (closest offset to 0 um)
    j0 = int(np.argmin(np.abs(np.array(kc))))
    i0_0 = i0s[j0]
    ct_0 = np.ascontiguousarray(slab[i0_0 : i0_0 + 16])
    calib_grid = []
    for gain in (0.75, 1.0, 1.35):
        for bias in (-15.0, 0.0, +15.0):
            row = {"gain": gain, "bias": bias, "offset_um": float(kc[j0] * 9.6)}
            for order in ("up", "down"):
                inp = ct_0 if order == "up" else ct_0[::-1].copy()
                pr = infer_resunet_fast(model, inp, valid, q10, iqr, stride=96, gain=gain, bias=bias)
                sc = score_map_letterseg(pr, valid, frames, nets, nshuf=2)
                row[order] = {"ls_mean": sc["ls_mean"], "ls_max": sc["ls_max"], "ink_share": sc["ink_share"]}
            calib_grid.append(row)
    print(f"  [{unit}] Completed 9-point (gain, bias) calibration sweep at {kc[j0]*9.6:+.0f} um.", flush=True)

    return {
        "unit": unit,
        "valid_cm2": float(valid.sum() * 9.6e-4 ** 2),
        "n_frames": len(frames),
        "q10": float(q10),
        "iqr": float(iqr),
        "k_centre": kc,
        "offsets_um": [float(k * 9.6) for k in kc],
        "ct_profile": ct_profile,
        "per": per,
        "best_peak": best_peak,
        "calib_grid": calib_grid,
    }, best_crops


def make_graphs(ctrl_1447, unit_results, best_crops, sample_w058):
    """Generate 3 publication-quality figures: depth scan dashboard, calibration/controls, and top-frames gallery."""
    # === FIGURE 1: 3x3 Depth Scan Dashboard (ResUNetAttn vs argus-v3 across all 3 surfaces) ===
    fig, axes = plt.subplots(3, 3, figsize=(17, 12.5), facecolor="white", dpi=130)
    ctrl_fwd_mean = 0.5 * (ctrl_1447["w058"]["fwd"]["ls_mean"] + ctrl_1447["w060"]["fwd"]["ls_mean"])
    ctrl_rev_mean = 0.5 * (ctrl_1447["w058"]["rev"]["ls_mean"] + ctrl_1447["w060"]["rev"]["ls_mean"])

    for col_i, unit in enumerate(UNITS):
        r = unit_results[unit]
        um = np.array(r["offsets_um"])
        arg = json.loads((ARGUS_DIR / f"any_{unit}.json").read_text())
        arg_um = np.array(arg["k_centre"]) * 9.6

        # Row 0: Ink Share vs Depth
        ax = axes[0, col_i]
        ax.plot(um, [x["ink_share"] for x in r["per"]["up"]], "o-", color="tab:blue", lw=2, ms=4, label="ResUNetAttn (up)")
        ax.plot(um, [x["ink_share"] for x in r["per"]["down"]], "s-", color="tab:orange", lw=2, ms=4, label="ResUNetAttn (down)")
        ax.plot(arg_um, [x["ink"] for x in arg["per"]["up"]], "--", color="tab:blue", alpha=0.45, lw=1.4, label="argus-v3 (up)")
        ax.plot(arg_um, [x["ink"] for x in arg["per"]["down"]], "--", color="tab:orange", alpha=0.45, lw=1.4, label="argus-v3 (down)")
        ax.axvline(0, color="k", lw=0.7, ls=":")
        ax.set_title(f"{unit} ({r['valid_cm2']:.1f} cm², {r['n_frames']} frames)", fontsize=11, fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("Predicted ink share (p > 0.5)")
        ax.set_ylim(-0.02, 0.62)
        ax.grid(alpha=0.25)
        if col_i == 0:
            ax.legend(fontsize=8, loc="upper right")

        # Row 1: Mirror-invariant LetterSeg score (mean & max frame) vs Depth
        ax = axes[1, col_i]
        ax.plot(um, [x["ls_mean"] for x in r["per"]["up"]], "o-", color="tab:blue", lw=2, ms=4, label="ResUNet mean (up)")
        ax.plot(um, [x["ls_mean"] for x in r["per"]["down"]], "s-", color="tab:orange", lw=2, ms=4, label="ResUNet mean (down)")
        ax.plot(um, [x["ls_max"] for x in r["per"]["up"]], "^:", color="tab:blue", alpha=0.65, ms=4, label="ResUNet max 1cm (up)")
        ax.plot(um, [x["ls_max"] for x in r["per"]["down"]], "v:", color="tab:orange", alpha=0.65, ms=4, label="ResUNet max 1cm (down)")
        ax.plot(arg_um, [0.5 * (x["lsA"] + x["lsB"]) for x in arg["per"]["up"]], "--", color="gray", alpha=0.6, lw=1.3, label="argus mean (up)")
        ax.axhline(ctrl_fwd_mean, color="tab:green", ls="-.", lw=1.3, label=f"1447 pos-ctrl ({ctrl_fwd_mean:+.3f})")
        ax.axhline(0.0, color="k", lw=0.6)
        ax.axvline(0, color="k", lw=0.7, ls=":")
        if col_i == 0:
            ax.set_ylabel("Mirror-invariant LetterSeg score")
        ax.set_ylim(-0.08, max(0.24, ctrl_fwd_mean + 0.06))
        ax.grid(alpha=0.25)
        if col_i == 0:
            ax.legend(fontsize=7.5, loc="upper right", ncol=1)

        # Row 2: Paired (up - down) LetterSeg contrast + CT density profile on twin axis
        ax = axes[2, col_i]
        diffs, lo_ci, hi_ci = [], [], []
        rng = np.random.default_rng(123)
        for u_row, d_row in zip(r["per"]["up"], r["per"]["down"], strict=True):
            ua = 0.5 * (np.array(u_row["lsA_frames"]) + np.array(u_row["lsB_frames"]))
            da = 0.5 * (np.array(d_row["lsA_frames"]) + np.array(d_row["lsB_frames"]))
            df = ua - da
            diffs.append(df.mean())
            boot = rng.choice(df, size=(2000, len(df))).mean(1)
            lo_ci.append(np.quantile(boot, 0.025))
            hi_ci.append(np.quantile(boot, 0.975))
        ax.fill_between(um, lo_ci, hi_ci, color="tab:purple", alpha=0.22, label="95% frame bootstrap CI")
        ax.plot(um, diffs, "o-", color="tab:purple", lw=2, ms=4, label="Paired (up − down)")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.axvline(0, color="k", lw=0.7, ls=":")
        ax.set_xlabel("Depth offset from released surface (µm)")
        if col_i == 0:
            ax.set_ylabel("LetterSeg (up − down)", color="tab:purple")
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(um, r["ct_profile"], "--", color="tab:brown", alpha=0.7, lw=1.6, label="Mean CT density")
        if col_i == 2:
            ax2.set_ylabel("Mean CT intensity", color="tab:brown")
        if col_i == 0:
            ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("PHerc. 1451 Unread-Scroll Dry Run: Zero-Shot ResUNetAttn vs. argus-v3 (Refereed by LetterSeg)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "depth_scan_graphs.png", bbox_inches="tight")
    plt.close(fig)

    # === FIGURE 2: Positive Control (PHerc1447) + Low-DOF (Gain, Bias) Calibration Heatmaps ===
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), facecolor="white", dpi=130)

    # Panel 0: PHerc1447 Positive Control (Forward vs Reversed Null) vs PHerc1451 best mean
    ax = axes[0]
    labels_bar = ["1447 w058", "1447 w060", "1451 w1451_11\n(best depth)", "1451 t3h_00\n(best depth)", "1451 t3yb_12\n(best depth)"]
    fwd_vals = [
        ctrl_1447["w058"]["fwd"]["ls_mean"],
        ctrl_1447["w060"]["fwd"]["ls_mean"],
        *[max(max(x["ls_mean"] for x in unit_results[u]["per"]["up"]), max(x["ls_mean"] for x in unit_results[u]["per"]["down"])) for u in UNITS],
    ]
    rev_vals = [
        ctrl_1447["w058"]["rev"]["ls_mean"],
        ctrl_1447["w060"]["rev"]["ls_mean"],
        *[
            (
                unit_results[u]["per"]["down"][int(np.argmax([x["ls_mean"] for x in unit_results[u]["per"]["up"]]))]["ls_mean"]
                if max(x["ls_mean"] for x in unit_results[u]["per"]["up"]) >= max(x["ls_mean"] for x in unit_results[u]["per"]["down"])
                else unit_results[u]["per"]["up"][int(np.argmax([x["ls_mean"] for x in unit_results[u]["per"]["down"]]))]["ls_mean"]
            )
            for u in UNITS
        ],
    ]
    x_pos = np.arange(len(labels_bar))
    ax.bar(x_pos - 0.18, fwd_vals, 0.35, color="tab:blue", label="Best/Fwd order")
    ax.bar(x_pos + 0.18, rev_vals, 0.35, color="tab:orange", label="Paired opposite order")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_bar, fontsize=8, rotation=15)
    ax.set_ylabel("Mean mirror-invariant LetterSeg")
    ax.set_title("Positive Control (1447) vs. PHerc. 1451")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panels 1-3: (gain, bias) calibration heatmaps for each PHerc1451 surface (best of up/down mean score)
    gains = [0.75, 1.0, 1.35]
    biases = [-15.0, 0.0, 15.0]
    for ui, unit in enumerate(UNITS):
        ax = axes[ui + 1]
        grid = np.zeros((3, 3))
        diff_g = np.zeros((3, 3))
        for row in unit_results[unit]["calib_grid"]:
            gi = gains.index(row["gain"])
            bi = biases.index(row["bias"])
            grid[gi, bi] = max(row["up"]["ls_mean"], row["down"]["ls_mean"])
            diff_g[gi, bi] = row["up"]["ls_mean"] - row["down"]["ls_mean"]
        im = ax.imshow(grid, cmap="coolwarm", vmin=-0.06, vmax=0.06)
        for gi in range(3):
            for bi in range(3):
                ax.text(bi, gi, f"{grid[gi,bi]:+.3f}\n(Δ{diff_g[gi,bi]:+.3f})", ha="center", va="center", fontsize=8, color="black")
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{b:+.0f}" for b in biases])
        ax.set_yticks(range(3)); ax.set_yticklabels([f"{g:.2f}×" for g in gains])
        ax.set_xlabel("Input offset (bias)")
        ax.set_ylabel("Input gain")
        ax.set_title(f"{unit}: (gain, bias) sweep at k≈0\nTop: max(up,dn), Bottom: up−dn", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "calibration_and_controls.png", bbox_inches="tight")
    plt.close(fig)

    # === FIGURE 3: Visual Gallery — 1447 Positive Control + Peak 1 cm Frames on All 3 PHerc. 1451 Surfaces ===
    fig, axes = plt.subplots(4, 4, figsize=(16, 15.5), facecolor="white", dpi=120)
    # Row 0: PHerc1447 w058 reference
    row0 = [
        (sample_w058["ct"], "gray", "PHerc1447 w058 (Pos. Ctrl)\nRaw CT (1 cm frame)"),
        (sample_w058["fwd"], "magma", f"ResUNetAttn FWD\nLetterSeg = {sample_w058['ls_fwd']:+.3f}"),
        (sample_w058["rev"], "magma", f"ResUNetAttn REV (null)\nLetterSeg = {sample_w058['ls_rev']:+.3f}"),
        (sample_w058["gt"], "gray", "Ground-truth labels\n(unseen during training)"),
    ]
    for ci, (img, cmap, title) in enumerate(row0):
        axes[0, ci].imshow(img, cmap=cmap, vmin=0 if cmap == "magma" else None, vmax=1 if cmap == "magma" else None)
        axes[0, ci].set_title(title, fontsize=9.5)
        axes[0, ci].axis("off")

    for ui, unit in enumerate(UNITS, start=1):
        bc = best_crops[unit]
        m = bc["meta"]
        up_ls = 0.5 * (unit_results[unit]["per"]["up"][m["j"]]["lsA_frames"][m["frame_idx"]] + unit_results[unit]["per"]["up"][m["j"]]["lsB_frames"][m["frame_idx"]])
        dn_ls = 0.5 * (unit_results[unit]["per"]["down"][m["j"]]["lsA_frames"][m["frame_idx"]] + unit_results[unit]["per"]["down"][m["j"]]["lsB_frames"][m["frame_idx"]])
        panels = [
            (bc["ct"], "gray", f"{unit} peak ({m['offset_um']:+.0f} µm)\nRaw CT (1 cm frame)"),
            (bc["up"], "magma", f"ResUNetAttn UP\nLetterSeg = {up_ls:+.3f}"),
            (bc["down"], "magma", f"ResUNetAttn DOWN\nLetterSeg = {dn_ls:+.3f}"),
            (bc["argus"], "magma", f"argus-v3 ({m['order']})\n(same depth & frame)"),
        ]
        for ci, (img, cmap, title) in enumerate(panels):
            axes[ui, ci].imshow(img, cmap=cmap, vmin=0 if cmap == "magma" else None, vmax=1 if cmap == "magma" else None)
            axes[ui, ci].set_title(title, fontsize=9.5)
            axes[ui, ci].axis("off")

    fig.suptitle("Visual Comparison: Unseen PHerc. 1447 Positive Control vs. Top-Scoring 1 cm Frames on PHerc. 1451", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "top_frames_gallery.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved all 3 figures to {OUT}/", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    print("Loading zero-shot ResUNetAttn (resunet_attn_only_best.pt) + LetterSeg foldA/foldB...", flush=True)
    model = ResUNetAttn(use_dino=False).cuda()
    model.load_state_dict(torch.load(MODEL_DIR / "resunet_attn_only_best.pt", map_location="cpu", weights_only=True))
    model.eval()
    nets = {f: LIB.LSM.load(f) for f in ("foldA", "foldB")}

    ctrl_1447, sample_w058 = run_positive_control_1447(model, nets)

    unit_results = {}
    best_crops = {}
    for unit in UNITS:
        res, crops = run_pherc1451_unit(unit, model, nets)
        unit_results[unit] = res
        best_crops[unit] = crops

    write_json(OUT / "summary.json", {"positive_control_1447": ctrl_1447, "pherc1451": unit_results})
    make_graphs(ctrl_1447, unit_results, best_crops, sample_w058)
    print(f"\nDone! Full report data in {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
