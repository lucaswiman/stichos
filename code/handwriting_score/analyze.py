import sys, os, pickle, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
from model_ratings import R as MR
OUT = "/home/lucaswiman/personal/scrollprize/outputs/handwriting_score"
T1 = pickle.load(open(f"{OUT}/tier1.pkl", "rb"))
KEY = json.load(open(f"{OUT}/rating_sheet_answer_key.json"))
NF = len(T1); NUL = ["N3a", "N4", "N5a"]
# model rating per frame: mean over real tile and its duplicate
rt = {}
for k in KEY:
    if k["kind"] in ("real", "dup"): rt.setdefault(k["fid"], []).append(MR[k["tile"]])
rating = np.array([np.mean(rt[r["frame"]["id"]]) for r in T1])
selfcons = np.mean([abs(v[0] - v[1]) for v in rt.values() if len(v) == 2])
weak = np.array([r["frame"]["weak"] for r in T1]); ink = np.array([r["cov"]["ink_frac"] for r in T1])
cell = np.array([(r["frame"]["y"] // r["frame"]["side"], r["frame"]["x"] // r["frame"]["side"]) for r in T1])
cid = np.unique(cell, axis=0, return_inverse=True)[1].ravel()

def zp(s_real, draws, eps):
    d = np.asarray(draws); med = np.median(d); mad = 1.4826 * np.median(np.abs(d - med))
    return (s_real - med) / (mad + eps), (1 + (d >= s_real).sum()) / (len(d) + 1)
def auroc(pos, neg):
    pos = np.asarray(pos)[:, None]; neg = np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())
def boot_rho(x, y, B=500, seed=0):
    rng = np.random.default_rng(seed); ids = np.unique(cid); out = []
    for _ in range(B):
        pick = rng.choice(ids, len(ids)); idx = np.concatenate([np.nonzero(cid == c)[0] for c in pick])
        if np.std(x[idx]) > 0 and np.std(y[idx]) > 0: out.append(spearmanr(x[idx], y[idx])[0])
    return np.percentile(out, [2.5, 97.5])

def signal_table(name, real, nulls, extra=None):
    """real: (NF,), nulls: {n: (NF,K)}"""
    eps = 0.05 * (np.percentile(real, 95) - np.percentile(real, 5))
    row = dict(signal=name, eps=eps, real_median=float(np.median(real)))
    pos = rating >= 2
    for n in nulls:
        z = np.array([zp(real[i], nulls[n][i], eps)[0] for i in range(NF)])
        p = np.array([zp(real[i], nulls[n][i], eps)[1] for i in range(NF)])
        row[n] = dict(z_med=float(np.median(z)), z_q25=float(np.percentile(z, 25)), z_q75=float(np.percentile(z, 75)),
                      z_med_rated3=float(np.median(z[rating >= 2.75])), frac_z_ge3=float((z >= 3).mean()), median_p=float(np.median(p)),
                      auroc_pooled_all=auroc(real, nulls[n].ravel()), auroc_pooled_rated_ge2=auroc(real[pos], nulls[n].ravel()),
                      auroc_paired_all=float(np.mean([(real[i] > nulls[n][i]).mean() + 0.5 * (real[i] == nulls[n][i]).mean() for i in range(NF)])))
        row[n]["_z"] = z
    r1 = spearmanr(real, weak); r2 = spearmanr(real, rating)
    row["rho_weak"] = float(r1[0]); row["rho_rating"] = float(r2[0]); row["rho_rating_ci"] = boot_rho(real, rating).tolist()
    row["rho_weak_ci"] = boot_rho(real, weak.astype(float)).tolist()
    # ink-fraction terciles
    q = np.quantile(ink, [1/3, 2/3]); terc = np.digitize(ink, q)
    row["rho_rating_within_ink_terciles"] = [float(spearmanr(real[terc == t], rating[terc == t])[0]) for t in range(3)]
    row["rho_with_ink"] = float(spearmanr(real, ink)[0]); row["rho_rating_ink"] = float(spearmanr(rating, ink)[0])
    return row

def calib(name, getter):
    """pseudo-frame z for each null type; also leave-one-out z on the null draws"""
    out = {}
    pr = {n: np.array([getter(r["calib"][n]["real"]) for r in T1]) for n in ("N3a", "N5a")}
    for n in ("N3a", "N5a"):
        cd = np.array([[getter(d) for d in r["calib"][n]["nulls"]] for r in T1])
        eps = 0.05 * (np.percentile(pr[n], 95) - np.percentile(pr[n], 5))
        z = np.array([zp(pr[n][i], cd[i], eps)[0] for i in range(NF)])
        d = np.array([[getter(x) for x in r["nulls"][n]] for r in T1]); loo = []
        for i in range(NF):
            for k in range(d.shape[1]):
                rest = np.delete(d[i], k); loo.append(zp(d[i, k], rest, eps)[0])
        out[n] = dict(z_median=float(np.median(z)), z_spread=float(1.4826 * np.median(np.abs(z - np.median(z)))), z_std=float(np.std(z)),
                      loo_median=float(np.median(loo)), loo_spread=float(1.4826 * np.median(np.abs(np.array(loo) - np.median(loo)))))
    return out

def get_B(key): return np.array([r["real"][key] for r in T1]), {n: np.array([[d[key] for d in r["nulls"][n]] for r in T1]) for n in NUL}

def phi_check():
    phi = np.array([r["real"]["phi"] for r in T1]); dev = np.minimum(phi % 180, 180 - phi % 180)
    tau = np.array([r["real"]["tau"] for r in T1])
    out = {}
    for lab, m in (("rated3", rating >= 2.75), ("rated>=2", rating >= 2), ("all", np.ones(NF, bool))):
        out[lab] = dict(n=int(m.sum()), frac_within5=float((dev[m] <= 5).mean()), median_dev=float(np.median(dev[m])))
    out["tau_median_over_H"] = float(np.median(tau[rating >= 2.75]) / 64); out["tau_iqr_over_H"] = (np.percentile(tau[rating >= 2.75], [25, 75]) / 64).tolist()
    return out, phi, tau

if __name__ == "__main__":
    tab = {}
    for key in ("B1", "B2"):
        real, nulls = get_B(key); t = signal_table(key, real, nulls); t["calibration"] = calib(key, lambda d, k=key: d[k]); tab[key] = t
    pc, phi, tau = phi_check()
    A1 = None
    if os.path.exists(f"{OUT}/a1_table.pkl"):
        A1 = pickle.load(open(f"{OUT}/a1_table.pkl", "rb"))
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items() if not k.startswith("_")}
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    res = dict(n_frames=NF, rating_selfconsistency_mean_abs_diff=float(selfcons), n_rating_hist={str(k): int((np.round(rating) == k).sum()) for k in range(4)},
               phi=pc, **{k: clean(v) for k, v in tab.items()})
    json.dump(res, open(f"{OUT}/results_B.json", "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])
    pickle.dump(dict(tab=tab, phi=phi, tau=tau, rating=rating), open(f"{OUT}/analysis_B.pkl", "wb"))
