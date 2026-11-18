import sys, os, pickle, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
OUT = A.OUT
a1 = pickle.load(open(f"{OUT}/a1.pkl", "rb")); assert len(a1) == A.NF, len(a1)
mx = lambda d: max(v["T10"] for v in d.values())
real = np.array([mx(r["real"]) for r in a1]); nulls = {n: np.array([[mx(d) for d in r["nulls"][n]] for r in a1]) for n in A.NUL}
t = A.signal_table("A1", real, nulls)
T = np.array([[r["real"][th]["T10"] for th in (0, 90, 180, 270)] for r in a1])
pref = {}
for lab, m in (("rated3", A.rating >= 2.75), ("rated>=2", A.rating >= 2), ("all", np.ones(A.NF, bool))):
    pref[lab] = dict(n=int(m.sum()), frac_0_gt_90_and_180=float(((T[m, 0] > T[m, 1]) & (T[m, 0] > T[m, 2]) & (T[m, 0] > T[m, 3])).mean()),
                     frac_0_gt_90=float((T[m, 0] > T[m, 1]).mean()), frac_0_gt_180=float((T[m, 0] > T[m, 2]).mean()),
                     frac_argmax_0=float((T[m].argmax(1) == 0).mean()), mean_T10=T[m].mean(0).tolist())
# T10 at theta=0 only vs null (fixed-orientation variant: no selection bonus)
real0 = T[:, 0]; nulls0 = {n: np.array([[d[0]["T10"] for d in r["nulls"][n]] for r in a1]) for n in A.NUL}
t0 = A.signal_table("A1_theta0", real0, nulls0)
# calibration (leave-one-out on null draws)
cal = {}
eps = 0.05 * (np.percentile(real, 95) - np.percentile(real, 5))
for n in ("N3a", "N5a"):
    loo = [A.zp(nulls[n][i, k], np.delete(nulls[n][i], k), eps)[0] for i in range(A.NF) for k in range(nulls[n].shape[1])]
    cal[n] = dict(loo_median=float(np.median(loo)), loo_spread=float(1.4826 * np.median(np.abs(np.array(loo) - np.median(loo)))))
t["calibration_loo"] = cal
times = [r["time"] for r in a1]
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, np.ndarray): return o.tolist()
    return o
res = dict(ckpt=a1[0]["ckpt"], orientation_preference=pref, A1=clean(t), A1_theta0=clean(t0), sec_per_frame_real_plus_nulls=float(np.mean(times)))
json.dump(res, open(f"{OUT}/results_A1.json", "w"), indent=1); print(json.dumps(res, indent=1))
pickle.dump(dict(real=real, nulls=nulls, T=T, z=t), open(f"{OUT}/a1_table.pkl", "wb"))
