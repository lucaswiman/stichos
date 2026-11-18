"""E2 metrics. usage: e2_metrics.py oof.npz [...] -> prints markdown"""
import sys, json, pickle, numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/hs_v2"
rows = json.load(open(f"{O}/limegs_key/all_windows.json")); B = pickle.load(open(f"{O}/limegs_B.pkl", "rb")); N = len(rows)
y = np.array([r["label"] == "positive" for r in rows]); rnd = np.array([r["round"] for r in rows])
def zp(s, d, eps):
    d = np.asarray(d, float); med = np.median(d); mad = 1.4826 * np.median(np.abs(d - med)); return (s - med) / (mad + eps)
def zmin(tag, key, appl):
    real = np.array([b[tag]["real"][key] if b[tag] else np.nan for b in B], float); real[real < -.5] = np.nan
    eps = 0.05 * (np.nanpercentile(real, 95) - np.nanpercentile(real, 5)); zs = []
    for n in appl:
        z = [zp(real[i], [d[key] for d in B[i][tag]["nulls"][n]], eps) if np.isfinite(real[i]) else np.nan for i in range(N)]; zs.append(z)
    return np.clip(np.min(np.array(zs), 0), -3, 10)
HS = np.nanmean(np.stack([zmin("c", "B1", ["N3a", "N5a"]), zmin("n", "B2", ["N4", "N5a"])]), 0)
ink = np.array([b["n"]["ink_frac"] if b["n"] else np.nan for b in B]); terc = np.digitize(ink, np.nanquantile(ink, [1/3, 2/3]))
key = json.load(open(f"{O}/limegs_key/key.json")); ids = {r["id"]: i for i, r in enumerate(rows)}; rat = np.array([ids[k["id"]] for k in key if k["id"] in ids])
def auc(s, m): ok = m & np.isfinite(s); return roc_auc_score(y[ok], s[ok]) if len(set(y[ok])) > 1 else np.nan
allm = np.ones(N, bool); mr = np.zeros(N, bool); mr[rat] = True
def avg(a, b): ok = np.isfinite(a) & np.isfinite(b); o = np.full(N, np.nan); o[ok] = rankdata(a[ok]) + rankdata(b[ok]); return o
print("| model | AUROC all | rater tiles | tercile lo/mid/hi | vs implied-neg | vs fibre-neg | rank-avg with HS_Bonly | HS_Bonly alone |\n|---|---|---|---|---|---|---|---|")
for f in sys.argv[1:]:
    s = np.load(f)["oof"]
    print(f"| {f.split('/')[-1]} | {auc(s, allm):.3f} | {auc(s, mr):.3f} | " + " / ".join(f"{auc(s, terc==t):.3f}" for t in range(3)) +
          f" | {auc(s, y|(rnd=='uncertainty_sampled_implied')):.3f} | {auc(s, y|(rnd=='gpu_verified_fiber')):.3f} | {auc(avg(s, HS), allm):.3f} | {auc(HS, allm):.3f} |")
