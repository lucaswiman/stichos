"""Dense version of the 'why region 1' check: the standard model's map of each region (tile AUROC 0.93-0.99 against the hand labels) is used
as a reference for EVERY tile, not only the few labelled ones. Per 512 px tile: correlation of a map with the standard map (both blurred
0.1 mm), before and after each kind of adaptation; then what predicts the tile-level change (starting agreement, fibre-grid strength of the CT,
banding of the starting map)."""
import sys, os, json, numpy as np, cv2
from scipy.stats import spearmanr
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"; REG = {"region 1": ("A2", "pilot"), "region 2": ("A2_r2", "pilot_r2")}
RUNS = {"real labels": ["oracle_s0"], "Idea 5, no anchor": ["i5_s0", "i5_s1", "i5_s2", "i5_s3"], "Idea 5 + coarse agreement": ["i5_s0_cons", "i5_s1_cons", "i5_s2_cons", "i5_s3_cons"], "pseudo-labels": ["pl_s0", "pl_s1"]}
bl = lambda x: cv2.GaussianBlur(x, (0, 0), 10)
def tc(P, C): return np.array([[np.corrcoef(P[y:y + 512, x:x + 512].ravel()[::7], C[y:y + 512, x:x + 512].ravel()[::7])[0, 1] for x in range(0, 3072, 512)] for y in range(0, 3072, 512)])
def grid_strength(ct):   # share of fine-scale CT power (periods 40-200 um) lying within 10 degrees of the two fibre axes
    x = ct.astype(np.float32); x = x - cv2.GaussianBlur(x, (0, 0), 12); p = np.abs(np.fft.fft2(x * np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1])))) ** 2
    fy = np.fft.fftfreq(x.shape[0])[:, None]; fx = np.fft.fftfreq(x.shape[1])[None]; r = np.hypot(fx, fy) * 1000 / 9.6; a = np.degrees(np.arctan2(fy, fx)) % 90; m = (r >= 5) & (r <= 25)
    return float(p[m & ((a < 10) | (a > 80))].sum() / p[m].sum())
def band(P):             # how much of the starting map's variance is row-to-row or column-to-column banding at 0.2-1 mm (fibre-following false ink)
    x = P - cv2.GaussianBlur(P, (0, 0), 50); rows = x.mean(1); cols = x.mean(0); return float((rows.var() + cols.var()) / max(x.var(), 1e-9))
allrows = []
for reg, (A, pd) in REG.items():
    C = np.load(f"{S}/{pd}/canon.npy").astype(np.float32) if reg != "region 1" else cv2.resize(cv2.imread("/home/lucaswiman/personal/scrollprize/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    Cb = bl(C); P0 = np.load(f"{S}/{A}/none/map000.npy").astype(np.float32); T0 = tc(bl(P0), Cb); ct = np.load(f"{S}/{pd}/s1_ds4_16pl.npy", mmap_mode="r")
    G = np.array([[grid_strength(np.asarray(ct[y:y + 512, x:x + 512]).mean(-1)) for x in range(0, 3072, 512)] for y in range(0, 3072, 512)]); Bd = np.array([[band(P0[y:y + 512, x:x + 512]) for x in range(0, 3072, 512)] for y in range(0, 3072, 512)])
    ink = np.array([[C[y:y + 512, x:x + 512].mean() for x in range(0, 3072, 512)] for y in range(0, 3072, 512)])
    print(f"\n===== {reg}: agreement of the starting map with the standard map, per tile (3 left | 3 right)   mean left {T0[:, :3].mean():.3f} right {T0[:, 3:].mean():.3f}"); print(np.round(T0, 2))
    print("fibre-grid strength of the CT per tile"); print(np.round(G, 2)); print("ink share in the standard map per tile"); print(np.round(ink, 2))
    for name, rs in RUNS.items():
        d = [tc(bl(np.load(f"{S}/{A}/{r}/map100.npy").astype(np.float32)), Cb) - T0 for r in rs if os.path.exists(f"{S}/{A}/{r}/map100.npy")]
        if not d: continue
        d = np.mean(d, 0); print(f"{name} ({len(rs)} runs): change of agreement per tile   mean left {d[:, :3].mean():+.3f} right {d[:, 3:].mean():+.3f}; tiles improved {int((d > 0.01).sum())}/36, worse {int((d < -0.01).sum())}/36"); print(np.round(d, 2))
        print("   Spearman of the tile change with: starting agreement %+.2f, CT grid strength %+.2f, banding of the starting map %+.2f, ink share %+.2f" % (spearmanr(d.ravel(), T0.ravel())[0], spearmanr(d.ravel(), G.ravel())[0], spearmanr(d.ravel(), Bd.ravel())[0], spearmanr(d.ravel(), ink.ravel())[0]))
        allrows.append((reg, name, d, T0, G, Bd))
print("\n===== both regions pooled (72 tiles): Spearman of the tile change with starting agreement / CT grid strength / banding")
for name in RUNS:
    rs = [r for r in allrows if r[1] == name]; d = np.concatenate([r[2].ravel() for r in rs]); print("  %-28s %+.2f / %+.2f / %+.2f" % (name, spearmanr(d, np.concatenate([r[3].ravel() for r in rs]))[0], spearmanr(d, np.concatenate([r[4].ravel() for r in rs]))[0], spearmanr(d, np.concatenate([r[5].ravel() for r in rs]))[0]))
