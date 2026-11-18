"""E6 analysis (mirrors e4_analyze): per-knob tables, regret, concordance (cluster bootstrap over 6 segments), per-scroll, gate, figure.
Pre-registered: gate on D2 blur 0; truth = per-frame mean AP over 48 frames; trivial baselines in best sign (generous)."""
import sys, os, json, glob, itertools, pickle, numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E6"; rng = np.random.default_rng(0)
fr = json.load(open(f"{R}/outputs/scoring_eval/L3/frames.json")); segs = sorted({f["seg"] for f in fr}); seg_i = np.array([segs.index(f["seg"]) for f in fr])
scroll = np.array([("0814" if "814" in f["seg"] else "0841" if "841" in f["seg"] else "0009B") for f in fr]); SCR = ["0814", "0841", "0009B"]
names = sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{O}/truth/*.json")); names = [n for n in names if os.path.exists(f"{O}/scores/{n}.pkl")]
TR = {n: json.load(open(f"{O}/truth/{n}.json")) for n in names}; SC = {n: pickle.load(open(f"{O}/scores/{n}.pkl", "rb")) for n in names}
ix = {n: i for i, n in enumerate(names)}; base = "base"
AP = np.array([[f["ap"] for f in TR[n]["frames"]] for n in names]); pooled = np.array([TR[n]["pooled_ap"] for n in names])
g = lambda n, f: np.array([f(r) for r in SC[n]["cov"]])
SF = {"D2_0": np.array([SC[n]["d2_0"] for n in names]), "D2_5.12": np.array([SC[n]["d2_5"] for n in names]),
      "B2_0": np.array([[r["B2"] for r in SC[n]["b2_0"]] for n in names]), "B2_5.12": np.array([[r["B2"] for r in SC[n]["b2_5"]] for n in names]),
      "ink": np.array([g(n, lambda r: r["ink"]) for n in names]), "ncomp": np.array([g(n, lambda r: r["ncomp_thr"]) for n in names]), "lap": np.array([g(n, lambda r: r["lapvar"]) for n in names])}
MAIN = ["D2_0", "D2_5.12", "B2_0", "B2_5.12"]; TRIV = ["ink", "ncomp", "lap"]
STD = np.array([g(n, lambda r: r["std"]) for n in names]); INKN = np.array([g(n, lambda r: r["ink_native"]) for n in names])
FRFLAG = (INKN > 0.6) | (INKN < 0.005) | (STD < 0.02); FL = np.array([(INKN[i].mean() > 0.6) or (INKN[i].mean() < 0.005) or (STD[i].mean() < 0.02) for i in range(len(names))])
def knob(n):
    if n == base: return "base"
    for p, k in (("k1_", "K1"), ("k2_", "K2"), ("k3", "K3"), ("k4_", "K4"), ("k5_", "K5"), ("k6_", "K6"), ("k7_", "K7")):
        if n.startswith(p): return k
KN = ["K1", "K2", "K3", "K4", "K5", "K6", "K7"]; KNOBS = {k: [base] + [n for n in names if knob(n) == k] for k in KN}; KNOBS = {k: v for k, v in KNOBS.items() if len(v) > 1}
SW = [k for k in ["K1", "K2", "K4", "K5", "K6"] if k in KNOBS]
def conc(sv, ap, mask=None, thr=0.01, pairs=None):
    c = t = 0
    for i, j in (pairs if pairs is not None else itertools.combinations(range(len(ap)), 2)):
        if mask is not None and (mask[i] or mask[j]): continue
        d = ap[i] - ap[j]
        if abs(d) < thr: continue
        t += 1; c += 1.0 if np.sign(sv[i] - sv[j]) == np.sign(d) else (0.5 if sv[i] == sv[j] else 0.0)
    return (c / t if t else np.nan), t
WP = sorted({(min(ix[a], ix[b]), max(ix[a], ix[b])) for v in KNOBS.values() for a, b in itertools.combinations(v, 2)})
def regret(k, sv, apv, mask=None):
    idx = [ix[n] for n in KNOBS[k] if not (mask is not None and mask[ix[n]])]
    return np.nan if len(idx) < 2 else max(apv[i] for i in idx) - apv[idx[int(np.argmax([sv[i] for i in idx]))]]
ALL = np.ones(len(fr), bool)
mf = lambda M, sel=ALL: M[:, sel].mean(1); apf = mf(AP)
orient = {s: max((1, -1), key=lambda sg: conc(sg * mf(SF[s]), apf)[0]) for s in TRIV}
# bootstrap: resample segments (6 clusters)
NB = 1000; BW = []
for _ in range(NB):
    pick = rng.integers(0, 6, 6); BW.append(np.array([(seg_i == s).sum() * 0 + sum(p == s for p in pick) for s in range(6)])[seg_i].astype(float))
def wm(M, w): return (M * w).sum(1) / w.sum()
lines = []; P = lambda s="": (lines.append(s), print(s))
P("# E6 label-free selection on three other scrolls (public 9 um HybridInk): results"); P()
RES = {}
def sc(s): return orient.get(s, 1) * SF[s]
def conc_ci(s, pairs=None, nb=500):
    pt, nt = conc(orient.get(s, 1) * mf(SF[s]), apf, None, pairs=pairs); bs = []
    for w in BW[:nb]:
        c, t = conc(orient.get(s, 1) * wm(SF[s], w), wm(AP, w), None, pairs=pairs)
        if t: bs.append(c)
    return pt, nt, np.percentile(bs, [2.5, 97.5])
CONC = {s: conc_ci(s) for s in MAIN + TRIV}; WCONC = {s: conc_ci(s, WP) for s in MAIN + TRIV}
REG = {s: {k: regret(k, orient.get(s, 1) * mf(SF[s]), apf) for k in KNOBS} for s in MAIN + TRIV}
REGP = {s: {k: regret(k, orient.get(s, 1) * mf(SF[s]), pooled) for k in KNOBS} for s in MAIN + TRIV}
gate = {}
for s in ("D2_0", "D2_5.12"):
    c = CONC[s][0]; nr = sum(REG[s][k] <= 0.01 for k in SW); beats = all(c > CONC[t][0] for t in TRIV); gate[s] = (c, nr, beats, c >= 0.8 and nr >= 4 and beats)
G = gate["D2_0"]
P(f"**GATE (D2 blur 0): {'PASS' if G[3] else 'FAIL'}** - concordance {G[0]:.3f} (need >=0.80), regret<=0.01 AP in {G[1]}/{len(SW)} sweep knobs {SW} (need >=4), beats all trivial baselines: {G[2]} ({', '.join(f'{t} {CONC[t][0]:.3f}' for t in TRIV)})."); 
P(f"D2 blur 5.12 for completeness: concordance {gate['D2_5.12'][0]:.3f}, regret ok in {gate['D2_5.12'][1]}/{len(SW)}, beats trivials {gate['D2_5.12'][2]} -> {'PASS' if gate['D2_5.12'][3] else 'FAIL'}."); P()
P(f"Configs: {len(names)}; frames 48 (8 per segment, 6 segments, 2 per scroll; CLUSTER bootstrap over only 6 segments, so CIs are wide and themselves unreliable; 1000 reps, 500 used for concordance CIs). Truth = per-frame mean AP on sparse labelled px (pooled AP also shown). Model = public HybridInk 9 um checkpoint; its training corpus is unverified and may include these segments (baseline AP is therefore possibly optimistic; this does not invalidate a knob-ranking test).")
P(f"Baseline mean AP {apf[ix[base]]:.4f} (pooled {pooled[ix[base]]:.4f}); per scroll: " + ", ".join(f"{s} {AP[ix[base]][scroll == s].mean():.4f}" for s in SCR) + "; per segment: " + ", ".join(f"{AP[ix[base]][seg_i == k].mean():.3f}" for k in range(6)))
P(f"Saturation guard (config: mean P>0.5 frac >0.6 or <0.005, or mean std<0.02): flagged configs = {[n for n in names if FL[ix[n]]] or 'none'}. Frames flagged by the same rule per config (of 48): " + (", ".join(f"{n}:{FRFLAG[ix[n]].sum()}" for n in names if FRFLAG[ix[n]].sum()) or "none"))
P(f"K4: gain is a no-op for this model (robust-MAD normalisation; max abs map difference gain 0.6 vs base on 2 frames = 0.0), so K4 = gamma on CT/255.")
P("\n## 1. Per-knob tables (AP fr = mean per-frame AP; * = argmax in knob; ink/ncomp/lap are raw trivial scores)")
cols = {"AP fr": apf, "AP pooled": pooled, **{s: mf(SF[s]) for s in SF}}
for k, v in KNOBS.items():
    idx = [ix[n] for n in v]; am = {c: idx[int(np.argmax([cols[c][i] * (orient.get(c, 1)) for i in idx]))] for c in cols}
    P(f"\n### {k}"); P("| setting | sat | " + " | ".join(cols) + " |"); P("|---|---|" + "---|" * len(cols))
    for n in v: i = ix[n]; P(f"| {n} | {'FLAG' if FL[i] else ''} | " + " | ".join(f"{cols[c][i]:.4f}{'*' if am[c]==i else ''}" for c in cols) + " |")
P("\n## 2. Selection regret (best AP in knob minus AP of score-picked setting; trivial baselines in best sign, orientation: " + ", ".join(f"{s} {orient[s]:+d}" for s in TRIV) + ")")
for lab, RG in (("Truth = per-frame mean AP (primary)", REG), ("Truth = pooled AP", REGP)):
    P(f"\n{lab}"); P("| score | " + " | ".join(KNOBS) + f" | knobs<=0.01 of sweep {SW} |"); P("|---|" + "---|" * (len(KNOBS) + 1))
    for s in MAIN + TRIV: P(f"| {s} | " + " | ".join(f"{RG[s][k]:.4f}" for k in KNOBS) + f" | {sum(RG[s][k] <= 0.01 for k in SW)} |")
P("\n## 3. Pairwise concordance, |dAP| >= 0.01 (CI = 2.5/97.5 pct of 6-segment cluster bootstrap)")
P("| score | all pairs (n) | CI | within-knob (n) | CI | pooled-AP truth | excl. flagged | Spearman(mean score, mean AP) |"); P("|---|---|---|---|---|---|---|---|")
for s in MAIN + TRIV:
    sv = orient.get(s, 1) * mf(SF[s]); a, w_ = CONC[s], WCONC[s]
    P(f"| {s}{' (sign %+d)' % orient[s] if s in TRIV else ''} | {a[0]:.3f} ({a[1]}) | [{a[2][0]:.2f},{a[2][1]:.2f}] | {w_[0]:.3f} ({w_[1]}) | [{w_[2][0]:.2f},{w_[2][1]:.2f}] | {conc(sv, pooled)[0]:.3f} | {conc(sv, apf, FL)[0]:.3f} | {spearmanr(sv, apf)[0]:+.2f} |")
P("\n## 4. Concordance per scroll (frames of that scroll only: 16 frames, 2 segments; config means and dAP recomputed within scroll; secondary target >=0.75 each)")
P("| score | " + " | ".join(SCR) + " |"); P("|---|" + "---|" * 3)
PS = {}
for s in MAIN + TRIV:
    r = []
    for sc_ in SCR:
        sel = scroll == sc_; c, t = conc(orient.get(s, 1) * mf(SF[s], sel), mf(AP, sel)); r.append((c, t))
    PS[s] = r; P(f"| {s} | " + " | ".join(f"{c:.3f} ({t})" for c, t in r) + " |")
P("D2_0 per-scroll >=0.75 in all three: " + str(all(c >= 0.75 for c, _ in PS["D2_0"])))
P("\n## 5. Settings vs base where D2 blur 0 disagrees with labels (|dAP| >= 0.01, opposite sign of dD2_0)")
fool = []
for k, v in KNOBS.items():
    for n in v:
        if n == base: continue
        i, j = ix[n], ix[base]; da = apf[i] - apf[j]; ds = mf(SF["D2_0"])[i] - mf(SF["D2_0"])[j]
        if abs(da) >= 0.01 and np.sign(da) != np.sign(ds): fool.append((abs(da), n)); P(f"- {k} {n}: dAP {da:+.4f}, dD2_0 {ds:+.3f}")
if not fool: P("none")
fool.sort(reverse=True); json.dump(dict(fooled=[n for _, n in fool]), open(f"{O}/fooled.json", "w"))
P("\nAll-pairs disagreements for D2_0 (|dAP|>=0.01): " + str(CONC['D2_0'][1] - round(CONC['D2_0'][0] * CONC['D2_0'][1])) + f" of {CONC['D2_0'][1]}")
k5 = [n for n in names if n.startswith("k5_sig0.1_")]
if len(k5) == 2: P(f"\nNoise floor: K5 sigma 0.1 seeds 1 vs 2: AP {apf[ix[k5[0]]]:.4f} vs {apf[ix[k5[1]]]:.4f}, D2_0 {mf(SF['D2_0'])[ix[k5[0]]]:.3f} vs {mf(SF['D2_0'])[ix[k5[1]]]:.3f}")
fig, axs = plt.subplots(2, 4, figsize=(18, 8)); col = {"base": "k", "K1": "tab:blue", "K2": "tab:orange", "K3": "tab:green", "K4": "tab:red", "K5": "tab:purple", "K6": "tab:brown", "K7": "tab:pink"}
for ax, s in zip(axs.ravel(), MAIN + TRIV):
    x = mf(SF[s])
    for i, n in enumerate(names): ax.scatter(x[i], apf[i], c=col[knob(n)], s=40, marker="x" if FL[i] else "o", label=knob(n))
    ax.set_xlabel(s); ax.set_ylabel("mean per-frame AP"); ax.set_title(f"{s} Spearman {spearmanr(x, apf)[0]:+.2f}")
h, l = axs[0, 0].get_legend_handles_labels(); u = dict(zip(l, h)); axs[0, 0].legend(u.values(), u.keys(), fontsize=7); axs[1, 3].axis("off")
plt.tight_layout(); plt.savefig(f"{O}/e6_score_vs_truth.png", dpi=110)
open(f"{O}/results_e6.md", "w").write("\n".join(lines)); print("saved")
