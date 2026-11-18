import json, pickle, csv, numpy as np
from scipy.stats import spearmanr, binomtest, wilcoxon
R = "/home/lucaswiman/personal/scrollprize"
o = json.load(open(f"{R}/outputs/scoring_eval/T1/zshift_frames.json"))
d = pickle.load(open(f"{R}/outputs/scoring_eval/E3/e3_scores.pkl", "rb"))["res"]
x = d["baseline"]["n"][0][0.0]; print("frame score record:", type(x).__name__, (list(x.keys()) if isinstance(x, dict) else x))
def sc(level, kind, i, blur):
    v = d[level][kind][i][blur]
    if isinstance(v, dict):
        for k in ("d2", "D2", "d2_z", "score"):
            if k in v: return float(v[k])
        raise KeyError(list(v.keys()))
    return float(v)
for kind in ("n", "c"):
    rows = [r for r in o[kind] if r["ok"]]
    dap = np.array([r["z12"] - r["base"] for r in rows]); fr = [r["frame"] for r in rows]
    print(f"\n[{kind}] frames with enough labels: {len(rows)}/{len(o[kind])}")
    print("  dAP (shift - base): mean %+.4f median %+.4f sd %.4f min %+.4f max %+.4f" % (dap.mean(), np.median(dap), dap.std(), dap.min(), dap.max()))
    print("  shift better in %d, worse in %d; |dAP|>=0.01: better %d worse %d; |dAP|>=0.03: better %d worse %d" % ((dap > 0).sum(), (dap < 0).sum(), (dap >= .01).sum(), (dap <= -.01).sum(), (dap >= .03).sum(), (dap <= -.03).sum()))
    try: print("  wilcoxon p = %.3g" % wilcoxon(dap).pvalue)
    except Exception as e: print(e)
    for blur in (0.0, 5.12):
        try:
            dd = np.array([sc("zshift12", kind, i, blur) - sc("baseline", kind, i, blur) for i in fr])
        except Exception as e: print("  score err", e); break
        rho = spearmanr(dd, dap)
        big = np.abs(dap) >= 0.01
        agree = (np.sign(dd[big]) == np.sign(dap[big]))
        print(f"  D2 blur {blur}: mean dD2 %+.3f; Spearman(dD2, dAP) %+.2f (p=%.3g); sign agreement on |dAP|>=0.01: %d/%d" % (dd.mean(), rho.statistic, rho.pvalue, agree.sum(), big.sum()))
        if kind == "n" and blur == 0.0: dd0 = dict(zip(fr, dd))
    if kind == "n": dapn = dict(zip(fr, dap))
# blind Fable pair calls on zshift12 pairs
key = {k["tile"]: k for k in json.load(open(f"{R}/outputs/scoring_eval/E3/pairs_key/key.json"))}
rat = {r["tile"].zfill(3): int(r["rating"]) for r in csv.DictReader(open(f"{R}/outputs/fable_labels/pairs.csv"))}
n = pref_base = 0; a = []; conf = []
for t, k in key.items():
    if k["level"] != "zshift12" or t not in rat: continue
    left_better = rat[t] <= 1; base_pref = left_better == (k["baseline_side"] == "left")
    n += 1; pref_base += base_pref
    if k["frame"] in dapn and abs(dapn[k["frame"]]) >= 0.01:
        a.append(base_pref == (dapn[k["frame"]] < 0)); conf.append(rat[t] in (0, 3))
print(f"\nBlind Fable judge on shifted-vs-unshifted pairs: prefers unshifted in {pref_base}/{n}")
print(f"  frames with |dAP|>=0.01 among judged pairs: {len(a)}; judge agrees with label truth in {sum(a)}")
