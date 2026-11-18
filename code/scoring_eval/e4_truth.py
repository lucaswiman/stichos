"""E4 truth axes per config map: label AP/AUROC pooled + per native frame (+ context frames), ink3d Pearson, saturation stats.
Incremental: caches per-config results in outputs/scoring_eval/E4/truth/NAME.json. usage: e4_truth.py [NAME...] (default all maps)"""
import sys, os, json, glob, numpy as np, cv2, zarr
from multiprocessing import Pool
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from e3_score import boxes, SC
R = "/home/lucaswiman/personal/scrollprize"; O = os.environ.get("E4_DIR", f"{R}/outputs/scoring_eval/E4"); os.makedirs(f"{O}/truth", exist_ok=True)
Y0, X0, N = 3584, 14336, 12288
lab = zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr", mode='r')['0'][Y0:Y0 + N, X0:X0 + N] > 127
sup = zarr.open_group(f"{R}/data/T1_labels/supervision.zarr", mode='r')['0'][Y0:Y0 + N, X0:X0 + N] > 127
i3 = np.load(f"{R}/outputs/scoring_eval/T1/ink3d_L0.npy")[Y0 // 4:Y0 // 4 + N // 4, X0 // 4:X0 // 4 + N // 4].astype(np.float32)
valid = cv2.blur((i3 > 0).astype(np.float32), (33, 33)) > 0.3
cb, nb = boxes()
def px(b): return [int(round(v / SC)) for v in b]
def ap_auc(l, s, m):
    return float(average_precision_score(l[m], s[m])), float(roc_auc_score(l[m], s[m]))
def job(name):
    p = f"{O}/truth/{name}.json"
    if os.path.exists(p): return name
    m = cv2.imread(f"{O}/maps/{name}.png", 0); r = {}
    r["AP"], r["AUROC"] = ap_auc(lab, m, sup)
    m4 = cv2.resize(m, (N // 4, N // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    r["ink3d_r"] = float(np.corrcoef(i3[valid], m4[valid])[0, 1])
    P = m.astype(np.float32) / 255
    r["sat"] = dict(frac_gt05=float((P > 0.5).mean()), std=float(P.std()), mean=float(P.mean()))
    for kind, bx in (("n", nb), ("c", cb)):
        rows = []
        for fi, b in enumerate(bx):
            y, x, S = px(b); sl = (slice(y, y + S), slice(x, x + S)); l = lab[sl]; sp = sup[sl]
            ok = sp.sum() >= 20000 and (l & sp).sum() >= 2000 and (sp & ~l).sum() >= 2000
            f = P[sl]
            row = dict(frame=fi, ok=bool(ok), frac_gt05=float((f > 0.5).mean()), std=float(f.std()))
            if ok: row["AP"], row["AUROC"] = ap_auc(l, m[sl], sp)
            rows.append(row)
        r["frames_" + kind] = rows
    json.dump(r, open(p, "w")); print(name, "AP %.4f" % r["AP"], flush=True); return name
if __name__ == "__main__":
    names = sys.argv[1:] or sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{O}/maps/*.png"))
    with Pool(4) as pl: pl.map(job, names, chunksize=1)
