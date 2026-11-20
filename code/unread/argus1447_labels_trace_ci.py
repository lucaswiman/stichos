"""Uncertainty and a style control for the tracing-vs-labels result (PHerc. 1447 w058 + w060, EVALUATION ONLY; 2026-11-20).
(a) Block bootstrap over 256 px cells (both windings pooled, 400 resamples, pixels subsampled 3x per axis): AUC and average precision of
    the tracing (argus_traceA / argus_traceB, from argus1447_labels_trace.py) minus the raw argus map, with 90% intervals.
(b) Style control without letter knowledge: the labels are drawn strokes of roughly constant width, as is the tracing. Redraw the argus map
    the same way: threshold, thin to a skeleton, redraw the skeleton at the labels' own stroke width (measured from the labels by distance
    transform), soft edges. If this matches the labels as well as the tracing does, the tracing's gain is drawing style, not the prior.
usage: argus1447_labels_trace_ci.py -> outputs/scorer_loss/argus1447_labels_trace_ci.md / .json"""
import sys, json, numpy as np, cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/unread"); import a1447_lib as LIB
rng = np.random.default_rng(0); CELLS = []; widths = []; V = {}
def redraw(M, t, width):
    sk = skeletonize(M > t); d = ndi.distance_transform_edt(~sk); return np.clip(1 - (d - width / 2) / 6, 0, 1).astype(np.float32)   # skeleton redrawn at the given stroke width, 6 px soft edge
for w in LIB.WR:
    d = LIB.load(w); lab, msk = d["lab"], d["msk"]; lm = lab & msk; sk = skeletonize(lm); dt = ndi.distance_transform_edt(lm); wl = float(2 * np.median(dt[sk & (dt > 2)])); widths.append(wl)
    maps = dict(raw=d["base"], traceA=np.load(f"{d['D']}/maps/argus_traceA.npy").astype(np.float32), traceB=np.load(f"{d['D']}/maps/argus_traceB.npy").astype(np.float32))
    for t in (0.3, 0.5, 0.7): maps[f"redrawn, threshold {t}"] = redraw(d["base"], t, wl)
    for t in (0.3, 0.5): maps[f"redrawn after blur 8 px, threshold {t}"] = redraw(cv2.GaussianBlur(d["base"], (0, 0), 8), t, wl)
    h, wd = lab.shape; sub = np.zeros((h, wd), bool); sub[::3, ::3] = True; k = msk & sub; yy, xx = np.nonzero(k); cid = (yy // 256) * 1000 + xx // 256
    for c in np.unique(cid): s = cid == c; CELLS.append(dict(y=lab[yy[s], xx[s]], **{n: m[yy[s], xx[s]] for n, m in maps.items()}))
    for n, m in maps.items(): V.setdefault(n, []).append((lab[msk], m[msk]))
    print(w, "label stroke width %.1f px (%.2f mm)" % (wl, wl * 0.0096), "| cells with labels", len(np.unique(cid)), flush=True)
names = list(V); full = {n: (float(roc_auc_score(np.concatenate([a for a, _ in V[n]]), np.concatenate([b for _, b in V[n]]))), float(average_precision_score(np.concatenate([a for a, _ in V[n]]), np.concatenate([b for _, b in V[n]])))) for n in names}
boot = {n: [] for n in names}
for _ in range(400):
    pick = rng.integers(0, len(CELLS), len(CELLS)); y = np.concatenate([CELLS[i]["y"] for i in pick])
    for n in names: p = np.concatenate([CELLS[i][n] for i in pick]); boot[n].append((roc_auc_score(y, p), average_precision_score(y, p)))
boot = {n: np.array(v) for n, v in boot.items()}; ci = lambda a: (float(np.percentile(a, 5)), float(np.percentile(a, 95)))
L = [f"PHerc. 1447 w058 + w060, inside the certainty mask; {len(CELLS)} cells of 256 px with labels; label stroke width {widths[0]:.0f} / {widths[1]:.0f} px. Difference to the raw argus map, 90% interval from a block bootstrap over cells.", "", "| Map | AUC | AP | AUC minus raw argus (90% interval) | AP minus raw argus (90% interval) | share of resamples with AUC above raw |", "|---|---|---|---|---|---|"]; out = {}
for n in names:
    dA = boot[n][:, 0] - boot["raw"][:, 0]; dP = boot[n][:, 1] - boot["raw"][:, 1]; out[n] = dict(auc=full[n][0], ap=full[n][1], d_auc=full[n][0] - full["raw"][0], d_auc_ci=ci(dA), d_ap=full[n][1] - full["raw"][1], d_ap_ci=ci(dP), p_above=float((dA > 0).mean()))
    L.append(f"| {'argus, raw' if n == 'raw' else 'argus, ' + n} | {full[n][0]:.3f} | {full[n][1]:.3f} | " + ("" if n == "raw" else f"{out[n]['d_auc']:+.3f} ({ci(dA)[0]:+.3f} to {ci(dA)[1]:+.3f}) | {out[n]['d_ap']:+.3f} ({ci(dP)[0]:+.3f} to {ci(dP)[1]:+.3f}) | {out[n]['p_above']:.0%}" if n != "raw" else " | | ") + " |")
json.dump(dict(cells=len(CELLS), label_stroke_width_px=widths, results=out), open(f"{R}/outputs/scorer_loss/argus1447_labels_trace_ci.json", "w"), indent=1); open(f"{R}/outputs/scorer_loss/argus1447_labels_trace_ci.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
