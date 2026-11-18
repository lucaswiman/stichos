"""S1.1 Can any scorer see a sheet switch? Composites at work-map resolution (562^2). python -I s11_seams.py [smoke]"""
import sys, pickle, time, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/joint_unroll")
from multiprocessing import Pool
smoke = len(sys.argv) > 1
import common as C
from e3_score import frame_job
pool = Pool(8)
from scipy.ndimage import gaussian_filter
from scipy.stats import binomtest
n = int(round(C.N * C.SC)); cb, nb = C.boxes()
R = C.load_work(C.BASE)
off = C.official_full()
def donor(dy, dx): return C.load_work(np.asarray(off[C.Y0 + dy:C.Y0 + dy + C.N, C.X0 + dx:C.X0 + dx + C.N]))
DON = {"line": donor(0, 6144), "anti": donor(6144, 4700)}
Rfull = cv2.imread(C.BASE, 0); Rs = C.load_work(np.roll(Rfull, (8, 8), (0, 1))); del Rfull
print("ink-ish mean R/line/anti", R.mean(), DON["line"].mean(), DON["anti"].mean(), flush=True)
sig = 2000 * C.SC
def mask(seed):
    g = gaussian_filter(np.random.default_rng(seed).standard_normal((n, n)), sig, mode="wrap"); return g > np.percentile(g, 70)
def jobs_for(P, kind):
    bx = cb if kind == "c" else nb
    return [(np.ascontiguousarray(P[y:y + s, x:x + s]), np.ones((s, s), bool), kind, 0.0) for y, x, s in bx]
ms = C.d2_models()
def score(P):
    r2 = pool.map(frame_job, jobs_for(P, "n")); r1 = pool.map(frame_job, jobs_for(P, "c"))
    return dict(D2=C.d2_frame_scores(ms, P, nb), B2=np.array([r["B2"] for r in r2]), T10=C.letter_t10(P, nb), B1=np.array([r["B1"] for r in r1]), ink=np.array([r["ink"] for r in r2]))
def frac(K, bx): return np.array([K[y:y + s, x:x + s].mean() for y, x, s in bx])
seeds = [0] if smoke else range(5)
t0 = time.time(); sR = score(R); print("R scored", time.time() - t0, flush=True)
res = dict(R=sR, runs=[])
for dn, D in DON.items():
    sD = score(D); res[f"donor_{dn}"] = sD
    for sd in seeds:
        K = mask(1000 + sd); Cm = np.where(K, D, R); C0 = np.where(K, Rs, R)
        res["runs"].append(dict(donor=dn, seed=sd, fn=frac(K, nb), fc=frac(K, cb), C=score(Cm), C0=score(C0)))
        print(dn, sd, "done", round(time.time() - t0), flush=True)
pickle.dump(res, open(f"{C.S1}/s11{'_smoke' if smoke else ''}.pkl", "wb"))
# ---- analysis
lines = ["| donor | scorer | seam frames (n) | C0>C wins | win rate | sign p | mean (C0-C) in SD(R) | R-frame mean | recip-only mean | donor-only mean |", "|---|---|---|---|---|---|---|---|---|---|"]
for dn in DON:
    runs = [r for r in res["runs"] if r["donor"] == dn]
    for sc in ("D2", "B2", "T10", "B1"):
        sdR = res["R"][sc][np.isfinite(res["R"][sc])].std()
        w = l = 0; diffs = []; rec = []; don = []
        for r in runs:
            f = r["fc"] if sc == "B1" else r["fn"]
            for i in range(len(f)):
                a, b = r["C0"][sc][i], r["C"][sc][i]
                if 0.2 <= f[i] <= 0.8 and np.isfinite(a) and np.isfinite(b):
                    diffs.append((a - b) / sdR); w += a > b; l += a < b
                if f[i] == 0 and np.isfinite(r["C"][sc][i]): rec.append(r["C"][sc][i])
                if f[i] >= 0.98 and np.isfinite(r["C"][sc][i]): don.append(r["C"][sc][i])
        nn = len(diffs); p = binomtest(int(w), int(w + l), .5).pvalue if w + l else np.nan
        lines.append(f"| {dn} | {sc} | {nn} | {w} | {w/max(nn,1):.0%} | {p:.2g} | {np.mean(diffs) if diffs else np.nan:+.2f} | {np.nanmean(res['R'][sc]):.3f} | {np.mean(rec) if rec else np.nan:.3f} (n={len(rec)}) | {np.mean(don) if don else np.nan:.3f} (n={len(don)}) |")
md = "\n".join(lines); print(md); open(f"{C.S1}/s11_table{'_smoke' if smoke else ''}.md", "w").write(md + "\n")
if not smoke:
    # contact sheet: R, line-composite seed 0, anti composite seed 0
    K = mask(1000); im = np.concatenate([R, np.where(K, DON["line"], R), np.where(K, DON["anti"], R)], 1)
    cv2.imwrite(f"{C.S1}/s11_composites.png", (im * 255).astype(np.uint8))
