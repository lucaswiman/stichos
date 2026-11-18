"""E4 analysis: tables, selection regret, pairwise concordance (moving-block bootstrap over frames), K7/K6 checks, figure, gate.
Pre-registered (before seeing results): D2 variant for the gate = blur 0 (D2_0); truth for concordance/regret = per-frame mean label AP on frames with
>=2000 pos & neg supervised px (pooled-AP version reported too); trivial baselines taken with their best orientation (generous to them)."""
import sys, os, json, glob, itertools, numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E4"
rng = np.random.default_rng(0)
names = sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{O}/truth/*.json"))
names = [n for n in names if os.path.exists(f"{O}/scores/{n}.json")]
TR = {n: json.load(open(f"{O}/truth/{n}.json")) for n in names}; SCO = {n: json.load(open(f"{O}/scores/{n}.json")) for n in names}
def short(n):
    if n.startswith("k5__"):
        d = dict(kv.split("=") for kv in n.split("__")[1:]); return f"k5_sig{d['wsig']}_seed{d['wseed']}"
    return n
okf = [i for i, r in enumerate(TR["base256"]["frames_n"]) if r["ok"]]; okc = [i for i, r in enumerate(TR["base256"]["frames_c"]) if r["ok"]]
SCORES = {"D2_0": ("n", lambda r: r["D2_0.0"]), "D2_5.12": ("n", lambda r: r["D2_5.12"]),
          "B2_0": ("n", lambda r: r["b0.0"]["B2"]), "B2_5.12": ("n", lambda r: r["b5.12"]["B2"]),
          "ink": ("n", lambda r: r["b0.0"]["ink"]), "ncomp": ("n", lambda r: r["b0.0"]["ncomp"]), "lap": ("n", lambda r: r["lap"])}
TRIV = ["ink", "ncomp", "lap"]; MAIN = ["D2_0", "D2_5.12", "B2_0", "B2_5.12"]
AP = np.array([[TR[n]["frames_n"][i]["AP"] for i in okf] for n in names])         # configs x frames
SF = {s: np.array([[f(SCO[n]["n"][i]) for i in okf] for n in names]) for s, (k, f) in SCORES.items()}
pooledAP = np.array([TR[n]["AP"] for n in names]); i3r = np.array([TR[n]["ink3d_r"] for n in names])
B1 = {b: np.array([np.mean([SCO[n]["c"][i][f"b{b}"]["B1"] for i in range(9)]) for n in names]) for b in (0.0, 5.12)}
APc = np.array([np.mean([TR[n]["frames_c"][i]["AP"] for i in okc]) for n in names]) if okc else None
def flagged(n):
    s = TR[n]["sat"]; return s["frac_gt05"] > 0.6 or s["frac_gt05"] < 0.005 or s["std"] < 0.02
FL = np.array([flagged(n) for n in names]); nflagfr = {n: sum(1 for r in SCO[n]["n"] if r["frac_gt05"] > 0.6 or r["frac_gt05"] < 0.005 or r["std"] < 0.02) for n in names}
ix = {n: i for i, n in enumerate(names)}
# knob membership
base = "base256"
def mem(prefix): return [base] + [n for n in names if n.startswith(prefix)]
KNOBS = {"K1": mem("k1_"), "K2": mem("k2_"), "K3": [base, "k3a_rev", "k3b_mirror", "k3c_rot90"], "K4": mem("k4_"), "K5": mem("k5__"), "K6": [base, "base128"]}
KNOBS = {k: [n for n in v if n in ix] for k, v in KNOBS.items()}
# frame blocks (8x8 grid, frame = i*8+j): 25 overlapping 4x4 windows
okpos = np.array(okf); blocks = []
for a in range(5):
    for b in range(5): blocks.append(np.array([k for k, f in enumerate(okf) if a <= f // 8 < a + 4 and b <= f % 8 < b + 4]))
def boot_w(): 
    w = np.zeros(len(okf)); 
    for bi in rng.integers(0, 25, 4):
        for k in blocks[bi]: w[k] += 1
    return w
NB = 1000; W = [boot_w() for _ in range(NB)]; W = [w for w in W if w.sum() > 0]
def wm(M, w): return (M * w).sum(1) / w.sum()
def conc(score, ap, mask=None, thr=0.01, pairs=None):
    n = len(ap); c = t = 0
    for i, j in (pairs or itertools.combinations(range(n), 2)):
        if mask is not None and (mask[i] or mask[j]): continue
        d = ap[i] - ap[j]
        if abs(d) < thr: continue
        t += 1; c += 1.0 if np.sign(score[i] - score[j]) == np.sign(d) else (0.5 if score[i] == score[j] else 0.0)
    return c / t if t else np.nan, t
def within_pairs():
    s = set()
    for k, v in KNOBS.items():
        for a, b in itertools.combinations([ix[n] for n in v], 2): s.add((min(a, b), max(a, b)))
    return sorted(s)
WP = within_pairs()
lines = []; P = lambda s="": (lines.append(s), print(s))
P("# E4 label-free selection: results"); P()
P(f"Configs scored: {len(names)}; frames used (>=2000 pos and >=2000 neg supervised px, 8x8 native 1 cm frames, stride ~0.28 frame so heavily overlapping): {len(okf)}/64; ctx (2 cm) frames with labels: {len(okc)}/9.")
corner = [0, 7, 56, 63]; P(f"Non-overlapping native frames (corner frames 0,7,56,63; frame=4167 px, crop=12288 px so at most 2x2): qualifying = {[c for c in corner if c in okf]} ({sum(c in okf for c in corner)}/4). p-values and CIs below use a moving-block bootstrap (4x4-frame blocks, 4 drawn per replicate, {len(W)} reps); effective sample is only a few independent frames.")
P(f"Saturation guard (whole map: P>0.5 fraction >0.6 or <0.005, or std(P)<0.02): flagged configs = {[short(n) for n in names if FL[ix[n]]] or 'none'}. Frames flagged by the same rule per config (of 64): " + ", ".join(f"{short(n)}:{nflagfr[n]}" for n in names if nflagfr[n]) + (" (none other)" if not any(nflagfr.values()) else ""))
P(); P("## 1. Per-knob tables (AP pooled = all supervised px; AP fr = mean over qualifying frames; scores are means over the same frames; * = argmax in knob; B1 = mean over the 9 ctx frames)"); 
mf = lambda M: M.mean(1)
for k, v in KNOBS.items():
    idx = [ix[n] for n in v]; apf = mf(AP)
    cols = {"AP pooled": pooledAP, "AP fr": apf, "ink3d r": i3r, **{s: mf(SF[s]) for s in SCORES}, "B1_0": B1[0.0], "B1_5.12": B1[5.12]}
    am = {c: idx[int(np.argmax([cols[c][i] for i in idx]))] for c in cols}
    P(f"\n### {k}"); P("| setting | sat | " + " | ".join(cols) + " |"); P("|---|---|" + "---|" * len(cols))
    for n in v:
        i = ix[n]; P(f"| {short(n)} | {'FLAG' if FL[i] else ''} | " + " | ".join(f"{cols[c][i]:.4f}{'*' if am[c]==i else ''}" for c in cols) + " |")
# K7 TTA
# regret
P("\n## 2. Selection regret (AP truth-best minus AP at score-picked setting; AP = per-frame mean / pooled). Sweep knobs for gate: K1 K2 K4 K5 K6. Trivial baselines in best orientation (sign with higher all-pair concordance; stated).")
def regret(knob, score, apv, sign=1, mask=None):
    idx = [ix[n] for n in KNOBS[knob] if not (mask is not None and mask[ix[n]])]
    if len(idx) < 2: return np.nan
    sv = sign * mf(SF[score]) if score in SF else sign * score
    return max(apv[i] for i in idx) - apv[idx[int(np.argmax([sv[i] for i in idx]))]]
apf = mf(AP); orient = {}
def _conc0(sv, ap):
    c = t = 0
    for i, j in itertools.combinations(range(len(ap)), 2):
        d = ap[i] - ap[j]
        if abs(d) >= 0.01: t += 1; c += float(np.sign(sv[i] - sv[j]) == np.sign(d))
    return c / max(t, 1)
for s in TRIV: orient[s] = max((1, -1), key=lambda sg: _conc0(sg * mf(SF[s]), apf))   # orientation = sign with higher all-pair concordance (generous to trivials)
SW = ["K1", "K2", "K4", "K5", "K6"]
def reg_table(apv, label, mask=None):
    P(f"\n{label}"); P("| score | " + " | ".join(KNOBS) + " | knobs with regret<=0.01 (of 5 sweep) |"); P("|---|" + "---|" * (len(KNOBS) + 1))
    out = {}
    for s in MAIN + TRIV:
        sg = orient.get(s, 1); r = {k: regret(k, s, apv, sg, mask) for k in KNOBS}; out[s] = r
        P(f"| {s}{' (sign %+d)' % sg if s in TRIV else ''} | " + " | ".join(f"{r[k]:.4f}" for k in KNOBS) + f" | {sum(r[k] <= 0.01 for k in SW if not np.isnan(r[k]))} |")
    return out
REGF = reg_table(apf, "Truth = per-frame mean AP (primary)"); REGP = reg_table(pooledAP, "Truth = pooled AP")
reg_table(apf, "Truth = per-frame mean AP, flagged configs excluded", FL) if FL.any() else None
# concordance
P("\n## 3. Pairwise concordance, |dAP| >= 0.01 (truth = per-frame mean AP; CI = 2.5/97.5 pct of moving-block bootstrap over frames, dAP re-evaluated per replicate)")
def conc_boot(s, pairs=None, mask=None, sign=1):
    sv0 = sign * mf(SF[s]); pt, nt = conc(sv0, apf, mask, pairs=pairs)
    bs = []
    for w in W[:300]:
        a, sv = wm(AP, w), sign * wm(SF[s], w); c, t = conc(sv, a, mask, pairs=pairs)
        if t: bs.append(c)
    return pt, nt, np.percentile(bs, [2.5, 97.5])
CONC = {}
P("| score | all pairs (n) | CI | within-knob pairs (n) | CI | pooled-AP truth, all | flagged excluded, all | Spearman(score, AP) all configs (frame-mean AP) |"); P("|---|---|---|---|---|---|---|---|")
for s in MAIN + TRIV:
    sg = orient.get(s, 1); a = conc_boot(s, None, None, sg); w_ = conc_boot(s, WP, None, sg); pp = conc(sg * mf(SF[s]), pooledAP)[0]
    ex = conc(sg * mf(SF[s]), apf, FL)[0] if FL.any() else float("nan"); sp = spearmanr(sg * mf(SF[s]), apf)[0]
    CONC[s] = (a[0], w_[0], pp, ex, sp)
    P(f"| {s}{' (sign %+d)' % sg if s in TRIV else ''} | {a[0]:.3f} ({a[1]}) | [{a[2][0]:.2f},{a[2][1]:.2f}] | {w_[0]:.3f} ({w_[1]}) | [{w_[2][0]:.2f},{w_[2][1]:.2f}] | {pp:.3f} | {ex:.3f} | {sp:+.2f} |")
for nm, b in (("B1_0 (ctx, config-level, no CI)", B1[0.0]), ("B1_5.12 (ctx, config-level, no CI)", B1[5.12])):
    P(f"| {nm} | {conc(b, APc)[0]:.3f} ({conc(b, APc)[1]}) vs ctx-frame AP | | | | | | {spearmanr(b, APc)[0]:+.2f} |")
# K7 / K6
P("\n## 4. Is-it-better-than-baseline cases (paired over qualifying frames; dAP CI via block bootstrap)")
P("| comparison | dAP frame-mean (CI) | dAP pooled | frames improved | " + " | ".join(f"d{s}" for s in MAIN) + " | D2_0 agrees with truth? | any main score agrees |"); P("|---|---|---|---|" + "---|" * len(MAIN) + "---|---|")
for a, b in (("k7_tta", "base256"), ("base128", "base256"), ("k7_tta", "base128"), ("k3b_mirror", "base256"), ("k3c_rot90", "base256")):
    if a not in ix or b not in ix: continue
    i, j = ix[a], ix[b]; d = AP[i] - AP[j]; bs = np.array([((AP[i] - AP[j]) * w).sum() / w.sum() for w in W]); ci = np.percentile(bs, [2.5, 97.5])
    ds = {s: SF[s][i].mean() - SF[s][j].mean() for s in MAIN}; ag = {s: np.sign(ds[s]) == np.sign(d.mean()) for s in MAIN}
    P(f"| {a} vs {b} | {d.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | {pooledAP[i]-pooledAP[j]:+.4f} | {(d>0).sum()}/{len(d)} | " + " | ".join(f"{ds[s]:+.3f}" for s in MAIN) + f" | {ag['D2_0']} | {[s for s in MAIN if ag[s]]} |")
# truth noise floor
P("\n## Truth noise floor")
k5 = [n for n in names if n.startswith("k5__wsig=0.1__")]
if len(k5) == 2: P(f"K5 sigma 0.1 two seeds: frame-mean AP {apf[ix[k5[0]]]:.4f} vs {apf[ix[k5[1]]]:.4f} (diff {abs(apf[ix[k5[0]]]-apf[ix[k5[1]]]):.4f}); pooled AP {pooledAP[ix[k5[0]]]:.4f} vs {pooledAP[ix[k5[1]]]:.4f}; D2_0 {mf(SF['D2_0'])[ix[k5[0]]]:.3f} vs {mf(SF['D2_0'])[ix[k5[1]]]:.3f}")
bsb = np.array([(AP[ix[base]] * w).sum() / w.sum() for w in W]); P(f"Block-bootstrap SD of baseline frame-mean AP: {bsb.std():.4f} (unpaired; paired differences are tighter, see section 4 CIs).")
# figure
fig, axs = plt.subplots(2, 4, figsize=(18, 8)); col = {"base": "k", "K1": "tab:blue", "K2": "tab:orange", "K3": "tab:green", "K4": "tab:red", "K5": "tab:purple", "K6": "tab:brown", "K7": "tab:pink"}
def kn(n):
    if n == base: return "base"
    if n == "base128": return "K6"
    if n == "k7_tta": return "K7"
    for p, k in (("k1_", "K1"), ("k2_", "K2"), ("k3", "K3"), ("k4_", "K4"), ("k5__", "K5")):
        if n.startswith(p): return k
panels = [(s, mf(SF[s]), apf, "frame-mean AP") for s in MAIN + TRIV] + [("B1_0 (ctx frames)", B1[0.0], APc, "ctx-frame mean AP")]
for ax, (s, x, y, yl) in zip(axs.ravel(), panels):
    for i, n in enumerate(names): ax.scatter(x[i], y[i], c=col[kn(n)], s=40, marker="x" if FL[i] else "o", label=kn(n))
    ax.set_xlabel(s); ax.set_ylabel(yl); ax.set_title(f"{s}  Spearman {spearmanr(x, y)[0]:+.2f}")
h, l = axs[0, 0].get_legend_handles_labels(); u = dict(zip(l, h)); axs[0, 0].legend(u.values(), u.keys(), fontsize=7)
plt.tight_layout(); plt.savefig(f"{O}/e4_score_vs_truth.png", dpi=110)
# gate
P("\n## 6. Gate (pre-registered: D2 blur 0 primary; blur 5.12 shown for completeness)")
for s in ("D2_0", "D2_5.12"):
    c_all = CONC[s][0]; nreg = sum(REGF[s][k] <= 0.01 for k in SW if not np.isnan(REGF[s][k])); beats = all(c_all > CONC[t][0] for t in TRIV)
    ok = c_all >= 0.8 and nreg >= 4 and beats
    P(f"- {s}: concordance {c_all:.3f} (need >=0.80: {'ok' if c_all>=.8 else 'FAIL'}); regret<=0.01 in {nreg}/5 sweep knobs (need >=4: {'ok' if nreg>=4 else 'FAIL'}); beats trivial baselines [{', '.join(f'{t} {CONC[t][0]:.3f}' for t in TRIV)}]: {'ok' if beats else 'FAIL'} -> {'PASS' if ok else 'FAIL'}")
# where fooled: per-knob pairs vs baseline
P("\n## Settings where D2_0 is fooled (setting vs base256: dAP vs dD2_0, opposite sign with |dAP|>=0.01)")
for k, v in KNOBS.items():
    for n in v:
        if n == base: continue
        i, j = ix[n], ix[base]; da = apf[i] - apf[j]; ds = mf(SF["D2_0"])[i] - mf(SF["D2_0"])[j]
        if abs(da) >= 0.01 and np.sign(da) != np.sign(ds): P(f"- {k} {short(n)}: dAP {da:+.4f} but dD2_0 {ds:+.3f}")
open(f"{O}/results_e4.md", "w").write("\n".join(lines)); print("saved")
