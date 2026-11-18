"""Boundary-tolerant label AP: ignore supervised pixels within k px of a label boundary, to test whether small AP
differences between maps (e.g. in-plane scale 0.84 vs 1.0) come from stroke-edge placement rather than from which strokes are found."""
import sys, json, numpy as np, cv2, zarr
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from e3_score import boxes, SC
R = "/home/lucaswiman/personal/scrollprize"; Y0, X0, N = 3584, 14336, 12288
lab = zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr", mode='r')['0'][Y0:Y0 + N, X0:X0 + N] > 127
sup = zarr.open_group(f"{R}/data/T1_labels/supervision.zarr", mode='r')['0'][Y0:Y0 + N, X0:X0 + N] > 127
l8 = lab.astype(np.uint8)
dist = np.where(lab, cv2.distanceTransform(l8, cv2.DIST_L2, 3), cv2.distanceTransform(1 - l8, cv2.DIST_L2, 3))  # px to nearest boundary
cb, nb = boxes()
def px(b): return [int(round(v / SC)) for v in b]
def ap8(m, l, k):  # exact AP for uint8 scores, ties grouped (matches sklearn)
    pos = np.bincount(m[k & l], minlength=256)[::-1].astype(np.float64); neg = np.bincount(m[k & ~l], minlength=256)[::-1].astype(np.float64)
    tp = np.cumsum(pos); fp = np.cumsum(neg); P = tp[-1]
    if P == 0 or fp[-1] == 0: return np.nan
    prec = tp / np.maximum(tp + fp, 1); return float((np.diff(np.concatenate([[0], tp / P])) * prec).sum())
names = sys.argv[1:] or ["base256", "k1_s0.84", "k1_s0.71", "k1_s1.19", "k4_g0.6", "k2_d0.75", "k7_tta", "base128"]
bands = [0, 8, 16, 32, 48]
maps = {n: cv2.imread(f"{R}/outputs/scoring_eval/E4/maps/{n}.png", 0) for n in names}
out = {"bands": bands, "pooled": {}, "frames": {}, "kept_frac": []}
keeps = {k: sup & (dist > k) for k in bands}
out["kept_frac"] = [float(keeps[k].sum() / sup.sum()) for k in bands]
print("supervised px kept per band:", dict(zip(bands, np.round(out["kept_frac"], 3))))
print("stroke half-width (median dist of label px to boundary x2 ~ width): median dist inside labels %.1f px, 90th pct %.1f px" % (np.median(dist[lab & sup]), np.percentile(dist[lab & sup], 90)))
print("| map | " + " | ".join(f"band {k}" for k in bands) + " |"); print("|---|" + "---|" * len(bands))
for n, m in maps.items():
    out["pooled"][n] = [ap8(m, lab, keeps[k]) for k in bands]
    print(f"| {n} | " + " | ".join("%.4f" % v for v in out["pooled"][n]) + " |")
fr = []
for fi, b in enumerate(nb):
    y, x, S_ = px(b); sl = (slice(y, y + S_), slice(x, x + S_)); l = lab[sl]; sp = sup[sl]
    if not (sp.sum() >= 20000 and (l & sp).sum() >= 2000 and (sp & ~l).sum() >= 2000): continue
    fr.append((fi, sl))
for n, m in maps.items():
    out["frames"][n] = {str(fi): [ap8(m[sl], lab[sl], keeps[k][sl]) for k in bands] for fi, sl in fr}
json.dump(out, open(f"{R}/outputs/scoring_eval/E4/band_ap.json", "w"))
ref = "base256"
print(f"\nper-frame, {len(fr)} labelled frames: mean dAP (map - {ref}) and frames where {ref} is better, by band")
for n in names:
    if n == ref: continue
    A = np.array([out["frames"][n][str(fi)] for fi, _ in fr]); B = np.array([out["frames"][ref][str(fi)] for fi, _ in fr]); d = A - B
    print(f"  {n:10s} " + "  ".join("%+.4f (%2d/%d)" % (np.nanmean(d[:, j]), int(np.nansum(d[:, j] < 0)), int(np.isfinite(d[:, j]).sum())) for j in range(len(bands))))
