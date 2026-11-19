"""Weave-copy index: how much of an ink map is just the CT's fibre weave. For a region, the CT is reduced to 12 'weave images': mean of the
planes in four depth groups (all 16, 0-5, 5-10, 10-15), each band-passed at three scales (0.04-0.19, 0.08-0.38, 0.15-0.58 mm). The index of a
map is the largest absolute correlation between the map and any weave image. Starting maps and the standard model's map sit near 0.1; maps of
a model that has collapsed into drawing the weave as strokes reach 0.3-0.6. Needs no labels, only the CT the map was made from.
usage: weave_copy.py   -> index for every checkpoint of every Scroll 1 adaptation run (weave.json per run), and how it relates to the dense truth."""
import sys, os, json, glob, numpy as np, cv2
from scipy.stats import spearmanr
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"; REGS = {"region 1": ("A2", "pilot"), "region 2": ("A2_r2", "pilot_r2")}; GROUPS = ((0, 16), (0, 6), (5, 11), (10, 16)); BANDS = ((4, 20), (8, 40), (16, 60))
def weave_images(ct, sub=4):
    """ct [H,W,16] uint8 -> [12, H/sub, W/sub] float32, each standardised."""
    out = []
    for a, b in GROUPS:
        c = np.asarray(ct[..., a:b]).astype(np.float32).mean(-1)
        for s1, s2 in BANDS: f = (cv2.GaussianBlur(c, (0, 0), s1) - cv2.GaussianBlur(c, (0, 0), s2))[::sub, ::sub]; out.append((f - f.mean()) / (f.std() + 1e-6))
    return np.stack(out)
def index(P, W, sub=4):
    p = P[::sub, ::sub].astype(np.float32); p = (p - p.mean()) / (p.std() + 1e-6); c = (W * p[None]).mean((1, 2)); return float(np.abs(c).max()), int(np.abs(c).argmax()), float(c[np.abs(c).argmax()])
if __name__ == "__main__":
    out = []; P_ = lambda s="": (out.append(s), print(s, flush=True)); C = json.load(open("/home/lucaswiman/personal/scrollprize/outputs/scoring_eval/HW/dense_holdout.json"))
    for reg, (A, pd) in REGS.items():
        W = weave_images(np.load(f"{S}/{pd}/s1_ds4_16pl.npy", mmap_mode="r")); canon = np.load(f"{S}/{pd}/canon.npy").astype(np.float32) if reg != "region 1" else cv2.resize(cv2.imread("/home/lucaswiman/personal/scrollprize/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        b = json.load(open(f"{S}/{A}/none/dense.json"))["0"]["s10"]; t0 = (b["left"] + b["right"]) / 2; w0 = index(np.load(f"{S}/{A}/none/map000.npy"), W)[0]; rows = []
        P_(f"\n**{reg}**: weave-copy index of the starting map {w0:.3f}, of the standard model's map {index(canon, W)[0]:.3f}")
        for d in sorted(glob.glob(f"{S}/{A}/*/dense.json")):
            r = os.path.basename(os.path.dirname(d)); dj = json.load(open(d)); wf = f"{S}/{A}/{r}/weave.json"; wj = json.load(open(wf)) if os.path.exists(wf) else {}
            if r == "none": continue
            for k in ("10", "25", "50", "100"):
                if k not in dj or not os.path.exists(f"{S}/{A}/{r}/map{int(k):03d}.npy"): continue
                if k not in wj: wj[k] = index(np.load(f"{S}/{A}/{r}/map{int(k):03d}.npy"), W)[0]
                if not (r.endswith("_avg") or r.endswith("R")) and f"{A}/{r}/{k}" in C: rows.append((r, int(k), (dj[k]["s10"]["left"] + dj[k]["s10"]["right"]) / 2 - t0, wj[k], C[f"{A}/{r}/{k}"]["Idea 5 (letter backbone)"], C[f"{A}/{r}/{k}"]["current scorer (R192)"]))
            json.dump(wj, open(wf, "w"))
        tr, w, s5, sc = (np.array([x[i] for x in rows]) for i in (2, 3, 4, 5)); col = tr < -0.10
        P_(f"{len(rows)} checkpoints: index by outcome: collapsed (truth change < -0.10, n={int(col.sum())}) median {np.median(w[col]):.3f} (10th pct {np.percentile(w[col], 10):.3f}); not collapsed (n={int((~col).sum())}) median {np.median(w[~col]):.3f} (90th pct {np.percentile(w[~col], 90):.3f}); improved > 0.02 (n={int((tr > 0.02).sum())}) median {np.median(w[tr > 0.02]) if (tr > 0.02).any() else float('nan'):.3f}")
        P_(f"Spearman with the truth change: index alone {spearmanr(-w, tr)[0]:+.3f}; Idea 5 alone {spearmanr(s5, tr)[0]:+.3f}; current scorer alone {spearmanr(sc, tr)[0]:+.3f}")
        for thr in (0.15, 0.20, 0.25):
            ok = w < thr; s5g = np.where(ok, s5, s5.min() - 1); scg = np.where(ok, sc, sc.min() - 1)
            P_(f"  gate at {thr}: flags {int((~ok & col).sum())}/{int(col.sum())} collapsed and {int((~ok & ~col).sum())}/{int((~col).sum())} others; Spearman of gated Idea 5 {spearmanr(s5g, tr)[0]:+.3f}, of gated current scorer {spearmanr(scg, tr)[0]:+.3f}")
        for lam in (5, 10, 20): P_(f"  Idea 5 - {lam} x max(index - {w0:.2f}, 0): Spearman {spearmanr(s5 - lam * np.maximum(w - w0, 0), tr)[0]:+.3f}")
    open(f"{S}/weave_copy.md", "w").write("\n".join(out) + "\n")
