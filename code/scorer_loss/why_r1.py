"""Why does the Idea 5 gradient help on the right half of region 1 and nowhere else? Diagnostics from saved maps and weights (no GPU).
1. Where the label-AP change sits: AP per 512 px tile (ranking inside the tile only) versus AP pooled over the half (also sensitive to
   brightness differences between tiles).
2. Label statistics per half.
3. Direction of the weight change: cosine between runs' updates (Idea 5, pseudo-labels, real labels), within and across regions, split by
   parameter group (depth fusion / normalisation layers)."""
import sys, os, json, numpy as np, torch
from sklearn.metrics import average_precision_score
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"; REG = {"region 1": ("A2", "pilot"), "region 2": ("A2_r2", "pilot_r2")}
def ap(P, ink, sup, n=200000, seed=0):
    idx = np.flatnonzero(sup.ravel());
    if len(idx) < 2000: return np.nan
    idx = np.random.default_rng(seed).choice(idx, min(len(idx), n), replace=False); y = ink.ravel()[idx] > 0
    return np.nan if y.mean() < 0.02 or y.mean() > 0.98 else average_precision_score(y, P.ravel()[idx])
RUNS = {"real labels": ["oracle_s0"], "Idea 5, no anchor": ["i5_s0", "i5_s1", "i5_s2"], "Idea 5 + coarse agreement": ["i5_s0_cons", "i5_s1_cons", "i5_s2_cons", "i5_s3_cons"], "pseudo-labels": ["pl_s0", "pl_s1"]}
for reg, (A, pd) in REG.items():
    L = np.load(f"{S}/{pd}/s1_ds4_lab.npz"); ink, sup = L["ink"], L["sup"]; P0 = np.load(f"{S}/{A}/none/map000.npy").astype(np.float32)
    print(f"\n===== {reg}"); print("labelled share of pixels, ink share of labelled: left %.2f, %.2f | right %.2f, %.2f" % ((sup[:, :1536] > 0).mean(), (ink[:, :1536] > 0)[sup[:, :1536] > 0].mean(), (sup[:, 1536:] > 0).mean(), (ink[:, 1536:] > 0)[sup[:, 1536:] > 0].mean()))
    def tiles(P): return np.array([[ap(P[y:y + 512, x:x + 512], ink[y:y + 512, x:x + 512], sup[y:y + 512, x:x + 512], 60000) for x in range(0, 3072, 512)] for y in range(0, 3072, 512)])
    T0 = tiles(P0); h0 = [ap(P0[:, :1536], ink[:, :1536], sup[:, :1536]), ap(P0[:, 1536:], ink[:, 1536:], sup[:, 1536:])]
    print("start: pooled AP left %.3f right %.3f | mean tile AP left %.3f right %.3f" % (h0[0], h0[1], np.nanmean(T0[:, :3]), np.nanmean(T0[:, 3:]))); print("start tile AP (rows top to bottom, 3 left columns | 3 right columns):"); print(np.round(T0, 2))
    print("mean start-map probability per tile:"); print(np.round(np.array([[P0[y:y + 512, x:x + 512].mean() for x in range(0, 3072, 512)] for y in range(0, 3072, 512)]), 2))
    for name, rs in RUNS.items():
        dT, dH, dM = [], [], []
        for r in rs:
            f = f"{S}/{A}/{r}/map100.npy"
            if not os.path.exists(f): continue
            P = np.load(f).astype(np.float32); dT.append(tiles(P) - T0); dH.append([ap(P[:, :1536], ink[:, :1536], sup[:, :1536]) - h0[0], ap(P[:, 1536:], ink[:, 1536:], sup[:, 1536:]) - h0[1]])
            dM.append(np.array([[P[y:y + 512, x:x + 512].mean() - P0[y:y + 512, x:x + 512].mean() for x in range(0, 3072, 512)] for y in range(0, 3072, 512)]))
        if not dT: continue
        dT, dH, dM = np.nanmean(dT, 0), np.mean(dH, 0), np.mean(dM, 0)
        print(f"\n{name} ({len(rs)} runs): pooled AP change left %+.3f right %+.3f | mean tile AP change left %+.3f right %+.3f" % (dH[0], dH[1], np.nanmean(dT[:, :3]), np.nanmean(dT[:, 3:]))); print("tile AP change:"); print(np.round(dT, 2)); print("change of mean probability per tile:"); print(np.round(dM, 2))
# 3. weight-update directions
def delta(A, r, k=100):
    f = f"{S}/{A}/{r}/step{k:03d}.pt"
    return torch.load(f, map_location="cpu") if os.path.exists(f) else None
import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
base = torch.load("/home/lucaswiman/personal/scrollprize/outputs/scoring_eval/L3/ckpt/main/step01200.pt", map_location="cpu", weights_only=True)["model"]
def vec(sd, grp):
    ks = [k for k in sd if (k.startswith("depth_fusion.") if grp == "depth" else (".norm." in k and not k.startswith("depth_fusion.")) if grp == "norm" else True)]
    return torch.cat([(sd[k].float() - base[k].float()).flatten() for k in ks])
cos = lambda a, b: float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))
D = {}
for reg, (A, _) in REG.items():
    for r in ("oracle_s0", "i5_s0", "i5_s1", "i5_s2", "i5_s0_cons", "i5_s1_cons", "pl_s0", "pl_s1"):
        d = delta(A, r)
        if d is not None: D[(reg, r)] = d
print("\n===== weight updates at step 100: norm of the change (all / depth fusion / normalisation), and cosine with the real-label update of the same region")
for (reg, r), d in D.items():
    o = D.get((reg, "oracle_s0")); print("%-9s %-11s |d| %.2f / %.2f / %.2f   cos with real labels: all %+.2f depth %+.2f norm %+.2f" % (reg, r, vec(d, "all").norm(), vec(d, "depth").norm(), vec(d, "norm").norm(), cos(vec(d, "all"), vec(o, "all")), cos(vec(d, "depth"), vec(o, "depth")), cos(vec(d, "norm"), vec(o, "norm"))))
print("\ncosine between updates (all parameters):")
for a, b in ((("region 1", "i5_s0"), ("region 1", "i5_s1")), (("region 1", "i5_s0"), ("region 2", "i5_s0")), (("region 1", "i5_s1"), ("region 2", "i5_s1")), (("region 1", "oracle_s0"), ("region 2", "oracle_s0")), (("region 1", "pl_s0"), ("region 2", "pl_s0")), (("region 1", "i5_s0_cons"), ("region 2", "i5_s0_cons")), (("region 1", "i5_s0"), ("region 1", "pl_s0"))):
    if a in D and b in D: print("  %s %s vs %s %s: %+.2f" % (*a, *b, cos(vec(D[a], "all"), vec(D[b], "all"))))
print("parameter groups:", {g: int(vec(D[("region 1", "oracle_s0")], g).numel()) for g in ("all", "depth", "norm")})
