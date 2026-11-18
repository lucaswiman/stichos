"""Rank agreement of automatic scores vs held-out truth across the ladder. python l3_analyze.py MEMBER... (in ladder order)"""
import sys, json, pickle, numpy as np
from scipy.stats import spearmanr, kendalltau, binomtest
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path("/home/lucaswiman/personal/scrollprize"); O = R / "outputs/scoring_eval/L3"
names = sys.argv[1:]; S = {n: pickle.load(open(O / "scores" / f"{n}.pkl", "rb")) for n in names}; F = len(S[names[0]]["truth"])
def arr(n, k):
    s = S[n]
    if k in ("ap", "auc", "dice05"): return np.array([t[k] for t in s["truth"]])
    if k in ("d2_0", "d2_5"): return np.array(s[k])
    if k in ("b2_0", "b2_5"): return np.array([x["B2"] for x in s[k]])
    if k == "ncomp_rank": return np.array([x["ncomp_rank"] for x in s["b2_0"]], float)
    if k == "ncomp_rank5": return np.array([x["ncomp_rank"] for x in s["b2_5"]], float)
    return np.array([c[k] for c in s["cov"]], float)
SC = ["d2_0", "d2_5", "b2_0", "b2_5", "ink", "ncomp_thr", "ncomp_rank", "lapvar"]
A = {k: np.stack([arr(n, k) for n in names]) for k in SC + ["ap", "auc", "dice05"]}   # [members, frames]
rng = np.random.default_rng(0); B = 2000; idx = rng.integers(0, F, (B, F))
def corr(truth, sc):
    return spearmanr(truth, sc)[0], kendalltau(truth, sc)[0]
out = []; out.append("## Truth per member (held-out frames, labels 1 vs 2 only; mean over %d frames; pooled in brackets)\n" % F)
out.append("| member | mean AP | pooled AP | mean AUROC | pooled AUROC | mean Dice@0.5 | ink frac | D2 b0 | D2 b5.12 | B2 b0 | B2 b5.12 | ncomp(P>.5) | ncomp(rank q.18) |"); out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for i, n in enumerate(names):
    T = S[n]["truth"]; pa = np.mean([t["ap"] for t in T])  # pooled approximations by pixel-weighted mean
    w = np.array([t["n"] for t in T], float); pw = lambda k: float((np.array([t[k] for t in T]) * w).sum() / w.sum())
    out.append(f"| {n} | {A['ap'][i].mean():.3f} | {pw('ap'):.3f} | {A['auc'][i].mean():.3f} | {pw('auc'):.3f} | {A['dice05'][i].mean():.3f} | {A['ink'][i].mean():.3f} | {A['d2_0'][i].mean():.2f} | {A['d2_5'][i].mean():.2f} | {A['b2_0'][i].mean():.3f} | {A['b2_5'][i].mean():.3f} | {A['ncomp_thr'][i].mean():.1f} | {A['ncomp_rank'][i].mean():.1f} |")
out.append("\n(pooled = pixel-weighted mean of per-frame values, not a re-pooled AP.)\n")
sub = {"all members": list(range(len(names))), "training-time ladder (main_*)": [i for i, n in enumerate(names) if n.startswith("main")],
       "main_s>=100 + handicaps": [i for i, n in enumerate(names) if not (n.startswith("main") and int(n.split("_s")[1]) < 100)]}
for truthk in ("ap", "auc"):
    out.append(f"## Rank agreement with truth = mean per-frame {truthk.upper()} (Spearman / Kendall, point estimate [bootstrap 95% over frames])\n")
    out.append("| score | " + " | ".join(sub) + " |"); out.append("|---|" + "---|" * len(sub))
    for k in SC:
        cells = []
        for sn, ii in sub.items():
            t0 = A[truthk][ii].mean(1); s0 = A[k][ii].mean(1); r, kt = corr(t0, s0)
            bs = []
            for b in range(B if truthk == "ap" else 400):
                bi = idx[b]; tb = A[truthk][ii][:, bi].mean(1); sb = A[k][ii][:, bi].mean(1); bs.append(corr(tb, sb))
            bs = np.array(bs); lo, hi = np.nanpercentile(bs[:, 0], [2.5, 97.5]); cells.append(f"{r:+.2f} / {kt:+.2f} [{lo:+.2f},{hi:+.2f}]")
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    out.append("")
# adjacent pairs in truth order (all members)
tm = A["ap"].mean(1); order = list(np.argsort(tm))
out.append("## Adjacent pairs in truth (mean AP) order: fraction of frames where the score prefers the truly better member (sign test, ties dropped)\n")
out.append("| worse -> better (AP diff) | frames where AP itself prefers better | " + " | ".join(SC) + " |"); out.append("|---|---|" + "---|" * len(SC))
pairrows = []
for a, b in zip(order[:-1], order[1:]):
    row = f"| {names[a]} -> {names[b]} ({tm[b]-tm[a]:+.3f}) | {(A['ap'][b] > A['ap'][a]).mean():.0%} |"
    for k in SC:
        d = A[k][b] - A[k][a]; w, l = int((d > 0).sum()), int((d < 0).sum()); p = binomtest(w, w + l, .5).pvalue if w + l else 1
        row += f" {w}/{w+l} ({w/max(1,w+l):.0%}) p={p:.2g} |"
    out.append(row)
out.append("\n## Handicapped variants vs main final (same step count): does the score drop?\n")
fin = [n for n in names if n.startswith("main")][-1]; fi = names.index(fin)
out.append("| variant | AP diff vs final | " + " | ".join(SC) + " |"); out.append("|---|---|" + "---|" * len(SC))
for n in names:
    if n.startswith("main"): continue
    i = names.index(n); row = f"| {n} | {tm[i]-tm[fi]:+.3f} |"
    for k in SC:
        d = A[k][fi] - A[k][i]; w, l = int((d > 0).sum()), int((d < 0).sum()); row += f" final>variant {w}/{w+l}, mean diff {A[k][fi].mean()-A[k][i].mean():+.3g} |"
    out.append(row)
txt = "\n".join(out); open(O / "results.md", "w").write(txt); print(txt)
# figure
fig, ax = plt.subplots(2, 4, figsize=(18, 8)); ax = ax.ravel()
for p, k in zip(ax, SC):
    bsm = np.stack([A[k][:, idx[b]].mean(1) for b in range(300)]); btm = np.stack([A["ap"][:, idx[b]].mean(1) for b in range(300)])
    for i, n in enumerate(names):
        c = "tab:red" if not n.startswith("main") else "tab:blue"
        p.errorbar(tm[i], A[k][i].mean(), xerr=1.96 * btm[:, i].std(), yerr=1.96 * bsm[:, i].std(), fmt="o", color=c, ms=5, lw=.8)
        p.annotate(n.replace("main_", ""), (tm[i], A[k][i].mean()), fontsize=7, xytext=(3, 3), textcoords="offset points")
    r, kt = corr(tm, A[k].mean(1)); p.set_title(f"{k}: Spearman {r:+.2f}, Kendall {kt:+.2f}"); p.set_xlabel("held-out mean per-frame AP (truth)"); p.set_ylabel(k)
fig.suptitle("L3: truth vs automatic score across the ink-model ladder (blue = training-time checkpoints, red = handicapped; bars = 95% frame bootstrap)")
fig.tight_layout(); fig.savefig(O / "l3_truth_vs_scores.png", dpi=110)
