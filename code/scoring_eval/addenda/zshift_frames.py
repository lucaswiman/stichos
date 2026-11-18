"""Per-frame label AP of the +12-layer depth-shifted map vs the unshifted stride-128 map, against per-frame D2 and the blind Fable pair calls."""
import sys, json, pickle, csv, numpy as np, cv2, zarr
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr, binomtest
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from e3_score import boxes, SC
R = "/home/lucaswiman/personal/scrollprize"
Y0, X0, N = 3584, 14336, 12288
lab = zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr", mode='r')['0'][Y0:Y0 + N, X0:X0 + N] > 127
sup = zarr.open_group(f"{R}/data/T1_labels/supervision.zarr", mode='r')['0'][Y0:Y0 + N, X0:X0 + N] > 127
cb, nb = boxes()
def px(b): return [int(round(v / SC)) for v in b]
maps = {"base": cv2.imread(f"{R}/outputs/scoring_eval/E4/maps/base128.png", 0), "z12": cv2.imread(f"{R}/outputs/scoring_eval/E3/pred_zshift12.png", 0)}
out = {}
for kind, bx in (("n", nb), ("c", cb)):
    rows = []
    for fi, b in enumerate(bx):
        y, x, S_ = px(b); sl = (slice(y, y + S_), slice(x, x + S_)); l = lab[sl]; sp = sup[sl]
        ok = sp.sum() >= 20000 and (l & sp).sum() >= 2000 and (sp & ~l).sum() >= 2000
        row = dict(frame=fi, ok=bool(ok), n_sup=int(sp.sum()))
        if ok:
            for k, m in maps.items(): row[k] = float(average_precision_score(l[sl[0].start*0:][sp] if False else l[sp], m[sl][sp]))
        rows.append(row)
    out[kind] = rows
for k, m in maps.items(): out["pooled_" + k] = float(average_precision_score(lab[sup], m[sup]))
json.dump(out, open(f"{R}/outputs/scoring_eval/T1/zshift_frames.json", "w"))
print("pooled AP base %.4f  z12 %.4f" % (out["pooled_base"], out["pooled_z12"]))
d = pickle.load(open(f"{R}/outputs/scoring_eval/E3/e3_scores.pkl", "rb"))["res"]
print("e3 frame record keys:", list(d["baseline"]["n"][0].keys()) if isinstance(d["baseline"]["n"][0], dict) else type(d["baseline"]["n"][0]))
