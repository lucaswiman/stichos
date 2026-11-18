"""LimeGS analysis: AUROC of HS signals vs LimeGS labels (+ within ink-fraction terciles), null separation, handedness
test, figures. Reads outputs/hs_v2/limegs_{B,A1}.pkl."""
import json, pickle, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/hs_v2"
rows = json.load(open(f"{O}/limegs_key/all_windows.json"))
B = pickle.load(open(f"{O}/limegs_B.pkl", "rb")); A = pickle.load(open(f"{O}/limegs_A1.pkl", "rb"))
N = len(A); rows = rows[:N]; B = B[:N]
y = np.array([r["label"] == "positive" for r in rows]); rnd = np.array([r["round"] for r in rows])
NUL = ["N3a", "N4", "N5a"]; APPL = {"A1": NUL, "B1": ["N3a", "N5a"], "B2": ["N4", "N5a"]}
idx = {(d["panel"], d["y"], d["x"]): d["v3"] for d in json.load(open(f"{R}/data/limegs_labels/full_index_complete.json"))}
v3 = np.array([idx.get((r["panel_or_segment"], r["y"], r["x"]), np.nan) for r in rows])

def zp(s, d, eps):
    d = np.asarray(d, float); med = np.median(d); mad = 1.4826 * np.median(np.abs(d - med)); return (s - med) / (mad + eps)
def zset(real, nulls, appl):
    eps = 0.05 * (np.nanpercentile(real, 95) - np.nanpercentile(real, 5))
    z = {n: np.array([zp(real[i], nulls[n][i], eps) if np.isfinite(real[i]) else np.nan for i in range(N)]) for n in nulls}
    zmin = np.clip(np.min(np.stack([z[n] for n in appl]), 0), -3, 10)
    return z, zmin

sig, nul = {}, {}
def bget(tag, key):
    real = np.array([b[tag]["real"][key] if b[tag] is not None else np.nan for b in B], float)
    nl = {n: np.array([[d[key] for d in b[tag]["nulls"][n]] if b[tag] is not None else [np.nan] * 10 for b in B], float) for n in NUL}
    real[real < -0.5] = np.nan   # B1 = -1 sentinel (too few valid rows)
    return real, nl
sig["ink_frac"] = np.array([b["n"]["ink_frac"] if b["n"] else np.nan for b in B]); sig["meanP"] = np.array([b["n"]["meanP"] if b["n"] else np.nan for b in B])
sig["ink_frac_2cm"] = np.array([b["c"]["ink_frac"] if b["c"] else np.nan for b in B])
for name, tag, key in (("B1_2cm", "c", "B1"), ("B2_1cm", "n", "B2"), ("B2_2cm", "c", "B2")):
    sig[name], nul[name] = bget(tag, key)
ENS = [k for k in A[0]["m0"]]
for e in ENS:
    sig[f"A1_{e}"] = np.array([a["m0"][e]["T10"] for a in A]); nul[f"A1_{e}"] = {n: np.array([[d[e]["T10"] for d in a["nulls"][n]] for a in A]) for n in NUL}
Z, ZMIN = {}, {}
for k in nul:
    Z[k], ZMIN[k] = zset(sig[k], nul[k], APPL[k[:2]])
zb = np.nanmean(np.stack([ZMIN["B1_2cm"], ZMIN["B2_1cm"]]), 0)
for e in ENS:
    sig[f"HS_{e}"] = 0.5 * ZMIN[f"A1_{e}"] + 0.5 * zb
sig["HS_Bonly"] = zb
for k in nul: sig[f"zmin_{k}"] = ZMIN[k]
sig["LimeGS_proxy_v4 (circular)"] = v3

def auc(s, m=None):
    m = np.ones(N, bool) if m is None else m
    ok = m & np.isfinite(s)
    if len(set(y[ok])) < 2: return np.nan
    return roc_auc_score(y[ok], s[ok])
ink = sig["ink_frac"]; q = np.nanquantile(ink, [1 / 3, 2 / 3]); terc = np.digitize(ink, q)
negI = rnd == "uncertainty_sampled_implied"; negF = rnd == "gpu_verified_fiber"; posB = rnd == "browse_all"
order = ["ink_frac", "meanP", "ink_frac_2cm", "B1_2cm", "B2_1cm", "B2_2cm", "zmin_B1_2cm", "zmin_B2_1cm", "HS_Bonly"] + \
        [f"A1_{e}" for e in ENS] + [f"zmin_A1_{e}" for e in ENS] + [f"HS_{e}" for e in ENS] + ["LimeGS_proxy_v4 (circular)"]
tab = []
for k in order:
    s = sig[k]
    tab.append(dict(signal=k, auroc=auc(s), auroc_terc=[auc(s, terc == t) for t in range(3)],
                    auroc_vs_implied_neg=auc(s, y | negI), auroc_vs_fiber_neg=auc(s, y | negF), auroc_browse_pos_only=auc(s, posB | ~y),
                    rho_ink=float(np.corrcoef(*[np.argsort(np.argsort(v)) for v in (s[np.isfinite(s) & np.isfinite(ink)], ink[np.isfinite(s) & np.isfinite(ink)])])[0, 1])))
# null separation
sep = []
for k in nul:
    for n in NUL:
        z = Z[k][n]; real = sig[k]; nd = nul[k][n]
        ok = np.isfinite(real)
        pooled = roc_auc_score(np.r_[np.ones(ok.sum()), np.zeros(nd[ok].size)], np.r_[real[ok], nd[ok].ravel()])
        okp = ok & y
        pooled_pos = roc_auc_score(np.r_[np.ones(okp.sum()), np.zeros(nd[okp].size)], np.r_[real[okp], nd[okp].ravel()])
        paired = float(np.nanmean([(real[i] > nd[i]).mean() + 0.5 * (real[i] == nd[i]).mean() for i in np.where(ok)[0]]))
        sep.append(dict(signal=k, null=n, applicable=n in APPL[k[:2]], z_med_pos=float(np.nanmedian(z[y])), z_med_neg=float(np.nanmedian(z[~y])),
                        frac_z_ge3_pos=float(np.nanmean(z[y] >= 3)), frac_z_ge3_neg=float(np.nanmean(z[~y] >= 3)),
                        auroc_pooled_real_vs_null=pooled, auroc_pooled_pos_vs_null=pooled_pos, auroc_paired=paired))
# handedness: mirror=0 is correct on Scroll 1
hand = []
rng = np.random.default_rng(0)
for e in ENS:
    for lab, m in (("all", np.ones(N, bool)), ("positives", y), ("negatives", ~y)):
        t0 = np.array([a["m0"][e]["T10"] for a in A])[m]; t1 = np.array([a["m1"][e]["T10"] for a in A])[m]
        a0 = np.array([a["m0"][e]["asym_mass"] for a in A])[m]; a1 = np.array([a["m1"][e]["asym_mass"] for a in A])[m]
        n0 = np.array([a["m0"][e]["asym_n50"] for a in A])[m]; n1 = np.array([a["m1"][e]["asym_n50"] for a in A])[m]
        d = t0 - t1; da = a0 - a1
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        nz = d != 0
        from scipy.stats import binomtest
        hand.append(dict(ensemble=e, frames=lab, n=int(m.sum()), mean_dT10=float(d.mean()), ci95=np.percentile(bs, [2.5, 97.5]).tolist(),
                         frac_m0_wins=float((d[nz] > 0).mean()) if nz.any() else np.nan,
                         sign_p=float(binomtest(int((d[nz] > 0).sum()), int(nz.sum())).pvalue) if nz.any() else np.nan,
                         pooled_asym_mass_m0=float(a0.sum()), pooled_asym_mass_m1=float(a1.sum()), frac_asym_m0_wins=float((da[da != 0] > 0).mean()) if (da != 0).any() else np.nan,
                         asym_n50_m0=int(n0.sum()), asym_n50_m1=int(n1.sum()), verdict="mirror=0" if d.mean() > 0 else "mirror=1"))
# orientation check (theta 0 vs 180, positives)
orient = {e: dict(frac_0_gt_180_pos=float((np.array([a["m0"][e]["T10"] - a["r180"][e]["T10"] for a in A])[y] > 0).mean()),
                  mean_d_pos=float(np.array([a["m0"][e]["T10"] - a["r180"][e]["T10"] for a in A])[y].mean())) for e in ENS}
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else round(float(o), 4)
    return o
res = dict(n=N, n_pos=int(y.sum()), n_neg=int((~y).sum()), ink_terciles=q.tolist(), auroc=tab, null_separation=sep, handedness=hand, orientation=orient)
json.dump(clean(res), open(f"{O}/limegs_results.json", "w"), indent=1)
# markdown tables
f = lambda v: "nan" if v is None or not np.isfinite(v) else f"{v:.3f}"
md = ["## AUROC vs LimeGS labels (pos=%d, neg=%d)" % (y.sum(), (~y).sum()), "", "| signal | AUROC | ink tercile low / mid / high | vs implied-neg only | vs fiber-neg only | browse-pos only | Spearman w/ ink |", "|---|---|---|---|---|---|---|"]
for t in tab:
    md.append(f"| {t['signal']} | {f(t['auroc'])} | {' / '.join(f(v) for v in t['auroc_terc'])} | {f(t['auroc_vs_implied_neg'])} | {f(t['auroc_vs_fiber_neg'])} | {f(t['auroc_browse_pos_only'])} | {f(t['rho_ink'])} |")
md += ["", "tercile counts pos/neg: " + ", ".join(f"{int((y & (terc == t)).sum())}/{int((~y & (terc == t)).sum())}" for t in range(3)), "",
       "## Null separation (z vs same-frame nulls, K=10)", "", "| signal | null | used in z_min | median z pos | median z neg | frac z>=3 pos | pooled AUROC real-vs-null (all) | pooled AUROC pos-vs-null | paired AUROC |", "|---|---|---|---|---|---|---|---|---|"]
for s in sep:
    md.append(f"| {s['signal']} | {s['null']} | {'y' if s['applicable'] else ''} | {f(s['z_med_pos'])} | {f(s['z_med_neg'])} | {f(s['frac_z_ge3_pos'])} | {f(s['auroc_pooled_real_vs_null'])} | {f(s['auroc_pooled_pos_vs_null'])} | {f(s['auroc_paired'])} |")
md += ["", "## Handedness (truth on Scroll 1: mirror=0)", "", "| ensemble | frames | n | mean T10(m0)-T10(m1) [95% CI] | frac frames m0 wins | sign-test p | asym prob mass m0 / m1 | asym dets>=0.5 m0 / m1 | verdict |", "|---|---|---|---|---|---|---|---|---|"]
for h in hand:
    md.append(f"| {h['ensemble']} | {h['frames']} | {h['n']} | {h['mean_dT10']:+.4f} [{h['ci95'][0]:+.4f}, {h['ci95'][1]:+.4f}] | {f(h['frac_m0_wins'])} | {h['sign_p']:.2g} | {h['pooled_asym_mass_m0']:.1f} / {h['pooled_asym_mass_m1']:.1f} | {h['asym_n50_m0']} / {h['asym_n50_m1']} | {h['verdict']} |")
md += ["", "## Orientation check (positives): frac T10(theta0) > T10(theta180)", "", " | ".join(f"{e}: {v['frac_0_gt_180_pos']:.2f} (mean d {v['mean_d_pos']:+.3f})" for e, v in orient.items())]
open(f"{O}/limegs_tables.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
# ROC figure
plt.figure(figsize=(6.5, 6))
for k in ["ink_frac", "B1_2cm", "B2_1cm", "HS_Bonly", "A1_OLD", "A1_NEW_ALL", "zmin_A1_NEW_ALL", "HS_NEW_ALL"]:
    if k not in sig: continue
    ok = np.isfinite(sig[k]); fp, tp, _ = roc_curve(y[ok], sig[k][ok]); plt.plot(fp, tp, label=f"{k} ({auc(sig[k]):.3f})")
plt.plot([0, 1], [0, 1], "k:", lw=0.8); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=8); plt.title("LimeGS labels: ROC of HS signals")
plt.tight_layout(); plt.savefig(f"{O}/limegs_roc.png", dpi=110)
# top / bottom ranked windows
D = np.load(f"{O}/limegs_frames.npz")
def sheet(key, fn):
    s = sig[key]; ok = np.where(np.isfinite(s))[0]; o = ok[np.argsort(-s[ok])]
    picks = [("top", o[:12]), ("bottom", o[-12:][::-1])]
    T = 160; canvas = np.full((2 * (T + 22), 12 * T, 3), 255, np.uint8)
    for r_, (lab, ids) in enumerate(picks):
        for c, i in enumerate(ids):
            g = (np.clip(D["Pn"][i].astype(np.float32) / 0.9, 0, 1) * 255).astype(np.uint8); g = cv2.resize(g, (T, T))
            canvas[r_ * (T + 22) + 22:r_ * (T + 22) + 22 + T, c * T:(c + 1) * T] = g[..., None]
            col = (0, 150, 0) if y[i] else (200, 0, 0)
            cv2.putText(canvas, f"{'POS' if y[i] else 'neg'} {s[i]:.2f}", (c * T + 3, r_ * (T + 22) + 16), 0, 0.45, col[::-1], 1)
    cv2.imwrite(f"{O}/{fn}", canvas)
for k, fn in (("HS_NEW_ALL", "limegs_topbottom_HS.png"), ("A1_NEW_ALL", "limegs_topbottom_A1.png"), ("B2_1cm", "limegs_topbottom_B2.png"), ("ink_frac", "limegs_topbottom_ink.png")):
    if k in sig: sheet(k, fn)
