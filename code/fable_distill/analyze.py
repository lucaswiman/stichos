import sys, json, glob, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/fable_distill"); from ftlib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES = f"{OD}/res"; ms0 = load_d2(); base = {s: predict_pairs(ms0, pairs(s)) for s in SETS}; np.savez(f"{OD}/baseline_diffs.npz", **base)
KEYS = ("agree_judge", "agree_truth", "tau", "auroc"); L = []
def ci(x, d, key, ref=None, nb=2000):
    r = np.random.default_rng(0); n = len(x); v = []
    for _ in range(nb):
        i = r.integers(0, n, n); dd = {k: d[k][i] for k in ("t", "truth")}; m = metrics(x[i], dd)[key]
        v.append(m - metrics(ref[i], dd)[key] if ref is not None else m)
    return np.nanpercentile(v, [2.5, 97.5])
def fmt(m, lo=None): return f"{m:.3f}" + (f" [{lo[0]:+.3f},{lo[1]:+.3f}]" if lo is not None else "")
L += ["## Baseline (un-fine-tuned D2, 5 folds x 8 views, blur 0)", "| set | n | agree judge | agree truth (n) | Kendall tau vs 4-level judge | AUROC judge direction |", "|---|---|---|---|---|---|"]
for s in SETS:
    d = pairs(s); m = metrics(base[s], d); L.append(f"| {s} | {m['n']} | {fmt(m['agree_judge'], ci(base[s], d, 'agree_judge'))} | {fmt(m['agree_truth'], ci(base[s], d, 'agree_truth'))} ({m['n_truth']}) | {m['tau']:.3f} | {m['auroc']:.3f} |")
d = pairs("T2"); ok = ~np.isnan(d["truth2"]); L.append(f"(T2 per-frame label-AP truth, {ok.sum()} pairs: baseline agreement {np.mean((base['T2'][ok] > 0) == (d['truth2'][ok] > .5)):.3f})")
L += ["", "## Leave-one-set-out (train on the other two sets; mean over 3 seeds; delta = fine-tuned minus baseline, 95% bootstrap CI over pairs of the 3-seed ensemble diff)",
      "| held-out set | n train pairs | lr/steps | metric | baseline | fine-tuned (mean of seeds, sd) | delta [CI] (seed-ensemble) |", "|---|---|---|---|---|---|---|"]
loso = {}
for H in SETS:
    fs = sorted(glob.glob(f"{RES}/lc_{H}_all_*.npz"))
    if not fs: continue
    Z = [np.load(f) for f in fs]; D = [z["diff"] for z in Z]; d = pairs(H); ens = np.mean(D, 0); loso[H] = ens
    mb = metrics(base[H], d); ms_ = [metrics(x, d) for x in D]; me = metrics(ens, d)
    for key in KEYS[:3]:
        vs = [m[key] for m in ms_]; L.append(f"| {H} | {int(Z[0]['n'])} | {float(Z[0]['lr'])}/{int(Z[0]['steps'])} | {key} | {mb[key]:.3f} | {np.mean(vs):.3f} ({np.std(vs):.3f}) | {me[key]-mb[key]:+.3f} [{ci(ens, d, key, base[H])[0]:+.3f},{ci(ens, d, key, base[H])[1]:+.3f}] |")
    ok = ~np.isnan(d["truth"]); L.append(f"| {H} | | | CI of agree_judge FT | | {fmt(me['agree_judge'], ci(ens, d, 'agree_judge'))} | |")
L += ["", "## Within-set 4-fold CV by frame (train only on the held set's other 3 folds; in-distribution reference)", "| set | metric | baseline | CV fine-tuned | delta [CI] |", "|---|---|---|---|---|"]
for S in SETS:
    fs = sorted(glob.glob(f"{RES}/cv_{S}_*.npz"))
    if len(fs) < 4: continue
    d = pairs(S); diff = np.zeros(len(d["t"]))
    for f in fs: z = np.load(f); diff[z["idx"]] = z["diff"]
    mb = metrics(base[S], d); me = metrics(diff, d)
    for key in KEYS[:3]: c = ci(diff, d, key, base[S]); L.append(f"| {S} | {key} | {mb[key]:.3f} | {me[key]:.3f} | {me[key]-mb[key]:+.3f} [{c[0]:+.3f},{c[1]:+.3f}] |")
# learning curve
fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharex="col"); L += ["", "## Learning curve (held-out set; mean +- sd over 3 seeds)", "| held-out | n train pairs | agree judge | agree truth | tau |", "|---|---|---|---|---|"]
for j, H in enumerate(SETS):
    d = pairs(H); mb = metrics(base[H], d); pts = {}
    for f in glob.glob(f"{RES}/lc_{H}_*_*.npz"):
        z = np.load(f); pts.setdefault(int(z["n"]), []).append(metrics(z["diff"], d))
    ns = sorted(pts)
    for i, key in enumerate(("agree_judge", "agree_truth")):
        mu = np.array([np.mean([m[key] for m in pts[n]]) for n in ns]); sd = np.array([np.std([m[key] for m in pts[n]]) for n in ns])
        ax[i, j].errorbar(ns, mu, sd, marker="o", capsize=3); ax[i, j].axhline(mb[key], color="gray", ls="--", label="un-fine-tuned D2"); ax[i, j].set_ylabel(key.replace("_", " ")); ax[i, j].set_xscale("log")
        if i == 0: ax[i, j].set_title(f"held-out {H} (n={len(d['t'])} pairs)")
        if i == 1: ax[i, j].set_xlabel("# judged training pairs (other two sets)")
    ax[0, 0].legend()
    for n in ns: L.append(f"| {H} | {n} | {np.mean([m['agree_judge'] for m in pts[n]]):.3f} +- {np.std([m['agree_judge'] for m in pts[n]]):.3f} | {np.mean([m['agree_truth'] for m in pts[n]]):.3f} +- {np.std([m['agree_truth'] for m in pts[n]]):.3f} | {np.mean([m['tau'] for m in pts[n]]):.3f} |")
plt.tight_layout(); plt.savefig(f"{OD}/learning_curve.png", dpi=120)
open(f"{OD}/tables.md", "w").write("\n".join(L)); print("\n".join(L))
