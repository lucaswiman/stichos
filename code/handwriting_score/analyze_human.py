"""Spearman / AUROC of HS signals against HUMAN ratings (outputs/labeler/ratings.csv), using whatever rows exist.
Duplicates: tiles of kind 'dup' are averaged with the frame's 'real' tile (self-consistency reported). Catch trials: 'null' tiles reported separately, never used as frames.
Usage: python -I analyze_human.py [ratings.csv]"""
import sys, os, json, pickle, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
OUT = "/home/lucaswiman/personal/scrollprize/outputs/handwriting_score"
CSV = sys.argv[1] if len(sys.argv) > 1 else "/home/lucaswiman/personal/scrollprize/outputs/labeler/ratings.csv"
if not os.path.exists(CSV): sys.exit(f"no ratings yet at {CSV}")
key = {k["tile"]: k for k in json.load(open(f"{OUT}/rating_sheet_answer_key.json"))}
rows = {}                                    # latest rating per tile (csv is append-only, later rows override)
for r in csv.DictReader(open(CSV)):
    try: rows[int(r["tile"])] = float(r["rating_0to3"])
    except (ValueError, KeyError): pass
print(f"{len(rows)} rated tiles of {len(key)}")
nul = [(key[t]["null"], v) for t, v in rows.items() if key[t]["kind"] == "null"]
if nul: print("catch trials (null tiles): n=%d, mean rating %.2f, frac rated>=2: %.2f" % (len(nul), np.mean([v for _, v in nul]), np.mean([v >= 2 for _, v in nul])))
by = {}
for t, v in rows.items():
    if key[t]["kind"] in ("real", "dup"): by.setdefault(key[t]["fid"], []).append(v)
pairs = [v for v in by.values() if len(v) == 2]
if pairs: print("self-consistency over %d duplicate pairs: mean |diff| %.2f, exact agreement %.2f" % (len(pairs), np.mean([abs(a - b) for a, b in pairs]), np.mean([a == b for a, b in pairs])))
T1 = pickle.load(open(f"{OUT}/tier1.pkl", "rb"))
idx = [i for i, r in enumerate(T1) if r["frame"]["id"] in by]
rating = np.array([np.mean(by[T1[i]["frame"]["id"]]) for i in idx])
print(f"{len(idx)} frames with a human rating; rating hist", np.bincount(np.round(rating).astype(int), minlength=4))
sig = {k: (np.array([T1[i]["real"][k] for i in idx]), {n: np.array([[d[k] for d in T1[i]["nulls"][n]] for i in idx]) for n in ("N3a", "N4", "N5a")}) for k in ("B1", "B2")}
if os.path.exists(f"{OUT}/a1.pkl"):
    a1 = pickle.load(open(f"{OUT}/a1.pkl", "rb")); m = {r["frame"]["id"]: r for r in a1}
    if all(T1[i]["frame"]["id"] in m for i in idx):
        mx = lambda d: max(v["T10"] for v in d.values())
        sig["A1"] = (np.array([mx(m[T1[i]["frame"]["id"]]["real"]) for i in idx]), {n: np.array([[mx(d) for d in m[T1[i]["frame"]["id"]]["nulls"][n]] for i in idx]) for n in ("N3a", "N4", "N5a")})
def auroc(p, n): p = np.asarray(p)[:, None]; n = np.asarray(n)[None]; return float(((p > n) + .5 * (p == n)).mean())
pos = rating >= 2
for k, (real, nulls) in sig.items():
    rho = spearmanr(real, rating)[0] if len(idx) > 3 else float("nan")
    s = f"{k}: spearman rho={rho:.3f}"
    if pos.sum() and (~pos).sum(): s += f" | AUROC rated>=2 vs rated<=1 frames={auroc(real[pos], real[~pos]):.3f}"
    for n, d in nulls.items():
        if pos.sum(): s += f" | AUROC(rated>=2 vs {n} draws)={auroc(real[pos], d.ravel()):.3f}"
    print(s)
