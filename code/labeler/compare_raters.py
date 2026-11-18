"""Compare all raters (human, Fable, Haiku, Luna, Terra) on both blind tile sets."""
import csv, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_raters import P, auroc, read_ratings, spearman


def haiku(setname):
    out = {}
    for f in sorted(glob.glob(f"{P}/haiku_labels/parts/{setname}_*.csv")):
        for r in csv.DictReader(open(f)):
            try:
                t, v = int(r["tile"]), int(r["rating"])
            except (ValueError, KeyError, TypeError):
                continue
            if v >= 0:
                out[t] = v
    return out


def raters(setname):
    human = f"{P}/labeler/ratings.csv" if setname == "set1" else f"{P}/labeler_limegs/ratings.csv"
    fable = f"{P}/fable_labels/ratings_{'104' if setname == 'set1' else 'limegs'}.csv"
    R = {"human": read_ratings(human), "fable-5.2": read_ratings(fable, "rating"), "haiku-5.5": haiku(setname)}
    for m in ("gpt-6-luna", "gpt-6.1-terra"):
        R[m] = read_ratings(f"{P}/api_labels/{m}/ratings_{setname}.csv", "rating")
    return R


def boot_ci(y, s, n=4000, seed=0):
    rng = np.random.default_rng(seed); y, s = np.asarray(y), np.asarray(s); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(auroc(s[i][y[i]], s[i][~y[i]]))
    return np.percentile(v, [2.5, 97.5])


print("=== Set 1: 104 Scroll 1 tiles; key: real vs synthetic null; duplicate pairs ===")
key = {k["tile"]: k for k in json.load(open(f"{P}/handwriting_score/rating_sheet_answer_key.json"))}
realtile = {k["fid"]: t for t, k in key.items() if k["kind"] == "real"}
R = raters("set1"); H = R["human"]
print(f"{'rater':14s} {'n':>4s} {'hist0-3':>18s} {'AUROC real>null':>15s} {'null>=2':>7s} {'real=0':>6s} {'dup exact':>9s} {'rho w/ human (real tiles)':>25s}")
for name, r in R.items():
    if not r:
        print(f"{name:14s} (none)"); continue
    real = [r[t] for t in r if key[t]["kind"] != "null"]; null = [r[t] for t in r if key[t]["kind"] == "null"]
    pairs = np.array([(r[t], r[realtile[k["fid"]]]) for t, k in key.items() if k["kind"] == "dup" and t in r and realtile[k["fid"]] in r])
    common = [t for t in r if t in H and key[t]["kind"] != "null"]
    rho = spearman([r[t] for t in common], [H[t] for t in common]) if name != "human" else float("nan")
    print(f"{name:14s} {len(r):4d} {str(np.bincount(list(r.values()), minlength=4).tolist()):>18s} {auroc(real, null):15.3f} "
          f"{np.mean(np.array(null) >= 2):7.2f} {np.mean(np.array(real) == 0):6.2f} {np.mean(pairs[:, 0] == pairs[:, 1]) if len(pairs) else float('nan'):9.2f} {rho:25.2f}")

print("\n=== Set 2: 150 LimeGS tiles; key: LimeGS positive/negative ===")
key2 = {int(k["tile"]): k for k in json.load(open(f"{P}/hs_v2/limegs_key/key.json"))}
R = raters("limegs"); H = R["human"]
print(f"{'rater':14s} {'n':>4s} {'AUROC':>6s} {'95% CI':>15s} {'acc(>=2)':>8s} {'TPR>=2':>6s} {'FPR>=2':>6s} {'TPR>=3':>6s} {'FPR>=3':>6s} {'rho w/ human':>12s}")
for name, r in R.items():
    if not r:
        print(f"{name:14s} (none)"); continue
    T = sorted(r); y = np.array([key2[t]["label"] == "positive" for t in T]); s = np.array([r[t] for t in T])
    lo, hi = boot_ci(y, s)
    tpr2, fpr2, tpr3, fpr3 = (s[y] >= 2).mean(), (s[~y] >= 2).mean(), (s[y] >= 3).mean(), (s[~y] >= 3).mean()
    acc = ((s >= 2) == y).mean()
    common = [t for t in T if t in H]
    rho = spearman([r[t] for t in common], [H[t] for t in common]) if name != "human" else float("nan")
    print(f"{name:14s} {len(r):4d} {auroc(s[y], s[~y]):6.3f}  [{lo:.3f},{hi:.3f}] {acc:8.2f} {tpr2:6.2f} {fpr2:6.2f} {tpr3:6.2f} {fpr3:6.2f} {rho:12.2f}")
