"""Phase 1: Reproduce all previous-round checkpoints under seamless central-96 moving-window logit inference + LetterSeg OCR."""

import json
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

import a1447_lib as LIB
import letterseg as LSM
import pages as PG
from dinovol_resunet_exp import OUT as DINO_DIR, ResUNetAttn
from plane_scale_train import write_json
from resunet_pretrain_and_scale import OUT as GATE_DIR, ResUNetHybridSeg
from wide_dense_adapt import load_pherc1447_winding, load_supervised_studio_tiles, prepare_tile_inputs_16

OUT = ROOT / "outputs/foundation/resunet_v3_combined"
ART_FIG = Path("/home/lucaswiman/.gemini/antigravity-cli/brain/2f124006-2c4d-4d35-8161-3438144e3d8e/figures")


@torch.inference_mode()
def infer_seamless(model, ct_16hw, q10, iqr, stride=32, batch_size=64, norm_mode="global", tta=4, device="cuda"):
    """Seamless central-96 Hann-window logit averaging (strictly inside supervised [16:112] region)."""
    model.eval()
    _, h, w = ct_16hw.shape
    pad = 32
    ct_pad = np.pad(ct_16hw, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    hp, wp = ct_pad.shape[1], ct_pad.shape[2]
    ys = list(range(0, max(1, hp - 128 + 1), stride))
    if ys[-1] + 128 < hp:
        ys.append(hp - 128)
    xs = list(range(0, max(1, wp - 128 + 1), stride))
    if xs[-1] + 128 < wp:
        xs.append(wp - 128)

    # Strictly inside supervised [16:112, 16:112] region so untrained 16px border gets ZERO weight!
    win = np.zeros(128, dtype=np.float32)
    win[16:112] = np.hanning(96).astype(np.float32) + 1e-3
    win2d = torch.from_numpy(np.outer(win, win)).to(device)
    acc = torch.zeros((hp, wp), device=device, dtype=torch.float32)
    wgt = torch.zeros((hp, wp), device=device, dtype=torch.float32)

    g_mu = float(ct_16hw.mean())
    g_sd = max(float(ct_16hw.std()), 1.0)
    coords = [(y, x) for y in ys for x in xs]

    for i in range(0, len(coords), batch_size):
        bc = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 128, x : x + 128] for y, x in bc]).astype(np.float32)
        t = torch.from_numpy(arr).to(device)
        if norm_mode == "per_tile":
            x_in = prepare_tile_inputs_16(t, q10, iqr)
        else:
            clean = ((t - g_mu) / g_sd).clamp(-6.0, 6.0)
            cal = ((t - q10) / iqr).clamp(-3.0, 5.0)
            x_in = torch.stack((clean, cal), dim=-4)

        lg_acc = torch.zeros((len(bc), 128, 128), device=device, dtype=torch.float32)
        for krot in range(tta):
            xr = x_in.rot90(krot, (-2, -1)) if krot else x_in
            with torch.autocast("cuda", torch.bfloat16):
                lg = model(xr).float()
            if krot:
                lg = lg.rot90(-krot, (-2, -1))
            lg_acc += lg / float(tta)

        for (y, x), lg in zip(bc, lg_acc, strict=True):
            acc[y : y + 128, x : x + 128] += lg * win2d
            wgt[y : y + 128, x : x + 128] += win2d

    logits = (acc / wgt.clamp_min(1e-6))[pad : pad + h, pad : pad + w]
    return logits.cpu().numpy()


def seam_ratio(prob_hw):
    gx = np.abs(np.diff(prob_hw, axis=1)).mean(0)
    gy = np.abs(np.diff(prob_hw, axis=0)).mean(1)
    return float(max(gx.max() / (np.median(gx) + 1e-6), gy.max() / (np.median(gy) + 1e-6)))


@torch.inference_mode()
def letterseg_and_ocr(prob_hw, mask_hw, nets, device="cuda"):
    """Compute mean mirror-invariant LetterSeg score across valid 1cm frames + top OCR on the K A frame."""
    h, w = prob_hw.shape
    frames = [
        (y, x)
        for y in range(0, h - 1023, 384)
        for x in range(0, w - 1023, 384)
        if mask_hw[y : y + 1024, x : x + 1024].mean() >= 0.30
    ]
    T = torch.from_numpy(prob_hw.astype(np.float32)).to(device)
    scores = []
    for y, x in frames:
        sub = T[y : y + 1024, x : x + 1024]
        sA = 0.5 * (LIB.lscore(nets["foldA"], sub, nshuf=4) + LIB.lscore(nets["foldA"], sub.flip(1), nshuf=4))
        sB = 0.5 * (LIB.lscore(nets["foldB"], sub, nshuf=4) + LIB.lscore(nets["foldB"], sub.flip(1), nshuf=4))
        scores.append(0.5 * (sA + sB))

    # OCR on frame index 5 (the K A frame on w058) if present, else best frame
    fi = 5 if len(frames) > 5 else int(np.argmax(scores))
    fy, fx = frames[fi]
    sub = T[fy : fy + 1024, fx : fx + 1024]
    X = PG.soft_rank(F.adaptive_avg_pool2d(sub[None, None], 192)).view(1, 1, 192, 192)
    zi, zc, zh = nets["foldA"](X)
    ctr = torch.sigmoid(zh[0, 0])
    pc = F.softmax(zc[0], dim=0)[:24]
    pk = (ctr == F.max_pool2d(ctr[None, None], 7, 1, 3)[0, 0]) & (ctr > 0.15)
    ys, xs = torch.nonzero(pk, as_tuple=True)
    dets = []
    for py, px in zip(ys.tolist(), xs.tolist()):
        p_cls = pc[:, max(0, py - 1) : min(48, py + 2), max(0, px - 1) : min(48, px + 2)].mean((1, 2))
        ci = int(p_cls.argmax())
        dets.append({"char": LSM.LET[ci], "ctr": round(float(ctr[py, px]), 3), "cls_p": round(float(p_cls[ci]), 3), "xy": [px * 4, py * 4]})
    dets.sort(key=lambda d: d["ctr"], reverse=True)
    return {
        "ls_mean": float(np.mean(scores)),
        "ls_max": float(np.max(scores)),
        "n_frames": len(frames),
        "ka_frame_ls": float(scores[fi]),
        "ka_frame_ocr": dets[:4],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = "cuda"

    # Quick CT intensity audit for PHerc. 1451 voids vs PHerc1447 intact papyrus (guides Phase 2 void negative mining)
    print("=== CT Air-Void vs Intact-Papyrus Audit ===", flush=True)
    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_winding("w058"), load_pherc1447_winding("w060")]
    for u in ("w1451_11", "t3h_00", "t3yb_12"):
        sl = np.load(ROOT / f"data/pherc1451_scan/{u}_slab.npy", mmap_mode="r")
        va = np.load(ROOT / f"data/pherc1451_scan/{u}_valid.npy")
        mid = sl.shape[0] // 2
        vals = sl[mid - 4 : mid + 4, ::4, ::4][:, va[::4, ::4]].astype(np.float32)
        qs = np.quantile(vals, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
        print(f"  1451 {u:8s}: q05={qs[0]:.1f} q10={qs[1]:.1f} q25={qs[2]:.1f} q50={qs[3]:.1f} q75={qs[4]:.1f} q90={qs[5]:.1f} (frac<40={(vals<40).mean():.2f})", flush=True)
    for w in eval_1447:
        vals = w["ct"][4:12, ::4, ::4][:, w["mask"][::4, ::4]].astype(np.float32)
        qs = np.quantile(vals, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
        print(f"  {w['name']:13s}: q05={qs[0]:.1f} q10={qs[1]:.1f} q25={qs[2]:.1f} q50={qs[3]:.1f} q75={qs[4]:.1f} q90={qs[5]:.1f} (frac<40={(vals<40).mean():.2f})", flush=True)

    print("\n=== Phase 1: Reproducing Previous-Round Checkpoints (Seamless stride=32, han96, global norm, 4xTTA) ===", flush=True)
    nets = {f: LSM.load(f) for f in ("foldA", "foldB")}
    prev_json = json.loads((GATE_DIR / "gate_results.json").read_text())

    specs = [
        ("dinovol_resunet_attn", lambda: ResUNetAttn(use_dino=False), DINO_DIR / "resunet_attn_only_best.pt", None),
        ("scratch_base_10pct", lambda: ResUNetHybridSeg((24, 48, 96, 192), 320, True), GATE_DIR / "scratch_base_10pct_best.pt", "scratch_base_10pct"),
        ("pretrained_base_10pct", lambda: ResUNetHybridSeg((24, 48, 96, 192), 320, True), GATE_DIR / "pretrained_base_10pct_best.pt", "pretrained_base_10pct"),
        ("scratch_pure_resunet_100pct", lambda: ResUNetHybridSeg((24, 48, 96, 192), 320, False), GATE_DIR / "scratch_pure_resunet_100pct_best.pt", "scratch_pure_resunet_100pct"),
        ("scratch_base_100pct", lambda: ResUNetHybridSeg((24, 48, 96, 192), 320, True), GATE_DIR / "scratch_base_100pct_best.pt", "scratch_base_100pct"),
        ("pretrained_base_100pct", lambda: ResUNetHybridSeg((24, 48, 96, 192), 320, True), GATE_DIR / "pretrained_base_100pct_best.pt", "pretrained_base_100pct"),
        ("scratch_scaled_100pct", lambda: ResUNetHybridSeg((32, 64, 128, 256), 384, True), GATE_DIR / "scratch_scaled_100pct_best.pt", "scratch_scaled_100pct"),
    ]

    repro = {}
    t0 = time.monotonic()
    for name, ctor, ckpt, prev_key in specs:
        model = ctor().to(device)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()

        # 841
        p841, t841 = [], []
        for it in eval_841:
            lg = infer_seamless(model, it["ct"], it["q10"], it["iqr"], stride=32, norm_mode="global", tta=4)
            m = it["mask"] > 0
            p841.append(lg[m]); t841.append(it["mask"][m] == 2)
        p841, t841 = np.concatenate(p841), np.concatenate(t841)
        row = {
            "PHerc0841": {"ap": float(average_precision_score(t841, p841)), "auc": float(roc_auc_score(t841, p841))},
        }
        for w_item in eval_1447:
            lg = infer_seamless(model, w_item["ct"], w_item["q10"], w_item["iqr"], stride=32, norm_mode="global", tta=4)
            lg_r = infer_seamless(model, w_item["ct"][::-1].copy(), w_item["q10"], w_item["iqr"], stride=32, norm_mode="global", tta=4)
            prob = 1.0 / (1.0 + np.exp(-np.clip(lg, -12, 12)))
            m = w_item["mask"]
            entry = {
                "ap": float(average_precision_score(w_item["ink"][m], lg[m])),
                "auc": float(roc_auc_score(w_item["ink"][m], lg[m])),
                "rev_auc_null": float(roc_auc_score(w_item["ink"][m], lg_r[m])),
                "seam_ratio": seam_ratio(prob),
            }
            if w_item["name"] == "PHerc1447_w058":
                entry["letterseg"] = letterseg_and_ocr(prob, m, nets)
            row[w_item["name"]] = entry

        macro_ap = float(np.mean([row["PHerc0841"]["ap"], row["PHerc1447_w058"]["ap"], row["PHerc1447_w060"]["ap"]]))
        macro_auc = float(np.mean([row["PHerc0841"]["auc"], row["PHerc1447_w058"]["auc"], row["PHerc1447_w060"]["auc"]]))
        row["macro_ap"] = macro_ap
        row["macro_auc"] = macro_auc
        if prev_key and prev_key in prev_json:
            old_ap = float(np.mean([prev_json[prev_key][k]["ap"] for k in ("PHerc0841", "PHerc1447_w058", "PHerc1447_w060")]))
            old_auc = float(np.mean([prev_json[prev_key][k]["auc"] for k in ("PHerc0841", "PHerc1447_w058", "PHerc1447_w060")]))
            row["delta_vs_old_inf"] = {"macro_ap": macro_ap - old_ap, "macro_auc": macro_auc - old_auc}
        repro[name] = row
        ocr_str = ", ".join(f"{d['char']}({d['cls_p']:.2f})" for d in row["PHerc1447_w058"]["letterseg"]["ka_frame_ocr"][:3])
        dlt = f" (ΔAP={row['delta_vs_old_inf']['macro_ap']:+.4f} ΔAUC={row['delta_vs_old_inf']['macro_auc']:+.4f})" if "delta_vs_old_inf" in row else ""
        print(
            f"  [{name:28s}] 841={row['PHerc0841']['ap']:.3f}/{row['PHerc0841']['auc']:.3f} | "
            f"w058={row['PHerc1447_w058']['ap']:.3f}/{row['PHerc1447_w058']['auc']:.3f} (rev={row['PHerc1447_w058']['rev_auc_null']:.2f}, seam={row['PHerc1447_w058']['seam_ratio']:.2f}x, ls={row['PHerc1447_w058']['letterseg']['ls_mean']:+.3f}, OCR={ocr_str}) | "
            f"w060={row['PHerc1447_w060']['ap']:.3f}/{row['PHerc1447_w060']['auc']:.3f} | Macro={macro_ap:.4f}/{macro_auc:.4f}{dlt} [{time.monotonic()-t0:.0f}s]",
            flush=True,
        )

    write_json(OUT / "phase1_repro_seamless.json", repro)
    print(f"\nSaved Phase 1 seamless reproduction to {OUT / 'phase1_repro_seamless.json'}", flush=True)


if __name__ == "__main__":
    main()
