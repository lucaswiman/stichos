"""E1 analysis. usage: e1_analyze.py in.pkl out.md"""
import sys, pickle, numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from e1_core import TRANSFORMS, ZSET
R = "/home/lucaswiman/personal/scrollprize"
d = pickle.load(open(sys.argv[1], "rb")); sel = d["sel"]; res = d["res"]
lab = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz")["label"][sel]
# reference: raw identity B1_2cm, B2_1cm over the 678 windows (limegs_B.pkl)
B = pickle.load(open(f"{R}/outputs/hs_v2/limegs_B.pkl", "rb"))
ref1 = np.array([b["c"]["real"]["B1"] for b in B if b["c"]]); ref1 = np.sort(ref1[ref1 > -0.5])
ref2 = np.sort(np.array([b["n"]["real"]["B2"] for b in B if b["n"]]))
def pct(x, ref): return np.searchsorted(ref, x, side="left") / len(ref) + 0.0
def arr(t, k): return np.array([res[i][t][k] for i in sel], float)
def s_of(t):
    b1 = arr(t, "B1"); b1 = np.where(b1 < -0.5, -1, b1)
    return 0.5 * (pct(b1, ref1) + pct(arr(t, "B2"), ref2))
S = {t: s_of(t) for t in TRANSFORMS}
sd = S["identity"].std(); pos = lab
auc = lambda s: roc_auc_score(lab, s)
a0 = auc(S["identity"])
rows = []
for t in TRANSFORMS:
    ds = S[t] - S["identity"]
    d1 = np.abs(arr(t, "B1") - arr("identity", "B1")); d2 = np.abs(arr(t, "B2") - arr("identity", "B2"))
    rows.append((t, np.median(np.abs(ds)) / sd, ds.mean(), ds[pos].mean(), auc(S[t]), np.max(d1), np.max(d2), np.median(d1), np.median(d2)))
# null-relative
def zp(s, dd, eps):
    dd = np.asarray(dd, float); med = np.median(dd); mad = 1.4826 * np.median(np.abs(dd - med)); return (s - med) / (mad + eps)
def zb_of(t):
    out = []
    for key, nl in (("B1", "nullB1"), ("B2", "nullB2")):
        real = arr(t, key); real = np.where(real < -0.5, np.nan, real)
        eps = 0.05 * (np.nanpercentile(real, 95) - np.nanpercentile(real, 5))
        zs = [[zp(real[j], res[i][t][nl][n], eps) for j, i in enumerate(sel)] for n in res[sel[0]][t][nl]]
        out.append(np.clip(np.min(np.array(zs), 0), -3, 10))
    return np.nanmean(out, 0)
Z = {t: zb_of(t) for t in ZSET}
zsd = Z["identity"].std()
out = [f"## E1 results ({'saturation-cap ON' if d['fix'] else 'baseline rank_maps'}), {len(sel)} frames ({pos.sum()} pos / {(~pos).sum()} neg)\n",
       f"between-frame SD of s = {sd:.4f}; AUROC(s, identity) = {a0:.4f}; reference: {len(ref1)} B1 / {len(ref2)} B2 values from limegs_B.pkl\n",
       "| transform | median abs ds / SD | mean ds | mean ds (pos) | AUROC | max abs dB1 | max abs dB2 | median abs dB1 | median abs dB2 |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows: out.append(f"| {r[0]} | {r[1]:.3f} | {r[2]:+.4f} | {r[3]:+.4f} | {r[4]:.3f} | {r[5]:.2e} | {r[6]:.2e} | {r[7]:.2e} | {r[8]:.2e} |")
out += ["", "### null-relative zb (K=10, nulls N3a/N5a for B1, N4/N5a for B2)", "| transform | median abs dz / SD | mean dz | AUROC |", "|---|---|---|---|"]
for t in ZSET: out.append(f"| {t} | {np.median(np.abs(Z[t]-Z['identity']))/zsd:.3f} | {np.nanmean(Z[t]-Z['identity']):+.3f} | {roc_auc_score(lab, np.nan_to_num(Z[t])):.3f} |")
# dose response on positives
P = pos; out += ["", "### dose-response (positives only)"]
al = ["identity", "alpha0.25", "alpha0.5", "alpha0.75", "alpha1"]
M_ = np.array([S[t][P] for t in al])
mono_nonstrict = np.mean(np.all(np.diff(M_, axis=0) <= 1e-12, axis=0)); mono_strict_ok = np.mean(np.all(np.diff(M_, axis=0) < 0, axis=0))
d0 = M_[0] - M_[1]; wins = int((d0 > 0).sum()); ties = int((d0 == 0).sum()); loss = int((d0 < 0).sum())
nn = wins + loss; p = binomtest(wins, nn, 0.5, alternative="greater").pvalue if nn else 1
out.append(f"- alpha ladder 0/.25/.5/.75/1 means on pos: {[round(float(m.mean()),4) for m in M_]}")
out.append(f"- frames monotone non-increasing in alpha: {mono_nonstrict:.2%} (strictly decreasing: {mono_strict_ok:.2%}); ")
out.append(f"- alpha=0 vs 0.25: wins {wins}, ties {ties}, losses {loss}; one-sided sign test (ties dropped) p={p:.3g}")
# also with alpha 0 vs 0.5
d5 = M_[0] - M_[2]; w5, l5 = int((d5 > 0).sum()), int((d5 < 0).sum()); out.append(f"- alpha=0 vs 0.5: wins {w5}, losses {l5}, p={binomtest(w5, w5+l5, .5, alternative='greater').pvalue:.3g}")
for nm, ts in (("blur 0/3/6/13", ["identity", "blur3", "blur6", "blur13"]), ("noise 0/.1/.2/.4", ["identity", "noise0.1", "noise0.2", "noise0.4"]), ("drop 0/.25/.5", ["identity", "drop0.25", "drop0.5"])):
    m = [float(S[t][P].mean()) for t in ts]; out.append(f"- {nm} mean s (pos): {[round(x,4) for x in m]} monotone={all(np.diff(m)<0)}")
# components of s separately for alpha ladder
for key in ("B1", "B2"):
    out.append(f"- alpha ladder mean raw {key} (pos): {[round(float(np.mean(arr(t,key)[P])),4) for t in al]}")
# nonmono: fraction of alpha0.25 effect
e25 = abs((S['alpha0.25'] - S['identity'])[pos].mean()); e50 = abs((S['alpha0.5'] - S['identity'])[pos].mean())
out.append(f"- mean ds at alpha .25 (pos) = {(S['alpha0.25']-S['identity'])[pos].mean():+.4f}, alpha .5 = {(S['alpha0.5']-S['identity'])[pos].mean():+.4f}")
open(sys.argv[2], "w").write("\n".join(out)); print("\n".join(out))
