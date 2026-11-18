"""Compare scorer arms on the existing truth: held-out-panel AUROC, E4 (Scroll 1 sweep), E5 (scale question), E6 (three other scrolls).
Same definitions as e4_analyze.py / e6_analyze.py: truth = per-frame mean label AP; concordance over config pairs with |dAP| >= 0.01;
regret = best AP in a knob minus AP at the score-picked setting. usage: hw_analyze.py ARM... -> outputs/scoring_eval/HW/results_hw.md"""
import sys, os, json, glob, itertools, pickle, numpy as np
from sklearn.metrics import roc_auc_score
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval"; arms = sys.argv[1:]
def conc(sv, ap, thr=0.01):
    c = t = 0
    for i, j in itertools.combinations(range(len(ap)), 2):
        d = ap[i] - ap[j]
        if abs(d) < thr: continue
        t += 1; c += 1.0 if np.sign(sv[i] - sv[j]) == np.sign(d) else (0.5 if sv[i] == sv[j] else 0.0)
    return (c / t if t else np.nan), t
def regret(members, sv, ap): return max(ap[i] for i in members) - ap[members[int(np.argmax([sv[i] for i in members]))]]
L = []; P = lambda s="": (L.append(s), print(s))
SC = {a: np.load(f"{O}/HW/{a}/scores.npz", allow_pickle=True) for a in arms}
# ---- held-out-panel AUROC on the 678 labelled windows
P("## Held-out-panel AUROC, 678 labelled windows"); P("| arm | AUROC |"); P("|---|---|")
for a in arms:
    z = np.load(f"{O}/E2/oof_a.npz" if a == "R192" else f"{O}/HW/{a}/oof.npz"); ok = np.isfinite(z["oof"]); yy = z["ytrue"] if "ytrue" in z.files else z["y"]
    P(f"| {a} | {roc_auc_score(yy[ok], z['oof'][ok]):.4f} |")
# ---- E4
n4 = [str(n) for n in SC[arms[0]]["e4_names"]]; TR = {n: json.load(open(f"{O}/E4/truth/{n}.json")) for n in n4}
okf = [i for i, r in enumerate(TR["base256"]["frames_n"]) if r["ok"]]; AP = np.array([[TR[n]["frames_n"][i]["AP"] for i in okf] for n in n4]); apf = AP.mean(1); ix = {n: i for i, n in enumerate(n4)}
K4 = {"K1 scale": ["base256"] + [n for n in n4 if n.startswith("k1_")], "K2 depth": ["base256"] + [n for n in n4 if n.startswith("k2_")], "K4 gain": ["base256"] + [n for n in n4 if n.startswith("k4_")],
      "K5 weight noise": ["base256"] + [n for n in n4 if n.startswith("k5__")], "K6 stride": ["base256", "base128"]}
P(); P(f"## E4, Scroll 1 sweep ({len(n4)} settings, {len(okf)} frames). Gate: concordance >= 0.80 and regret <= 0.01 in >= 4 of 5 knobs")
P("| arm | concordance (pairs) | " + " | ".join(f"regret {k}" for k in K4) + " | knobs <= 0.01 | K1 pick | score: s0.84 minus base256 (labels: %+.4f AP) |" % (apf[ix["k1_s0.84"]] - apf[ix["base256"]])); P("|---|---|" + "---|" * len(K4) + "---|---|---|")
for a in arms:
    sv = SC[a]["e4"][:, okf].mean(1); c, t = conc(sv, apf); rg = {k: regret([ix[n] for n in v], sv, apf) for k, v in K4.items()}
    k1 = K4["K1 scale"]; pick = k1[int(np.argmax([sv[ix[n]] for n in k1]))]
    P(f"| {a} | {c:.3f} ({t}) | " + " | ".join(f"{rg[k]:.4f}" for k in K4) + f" | {sum(v <= 0.01 for v in rg.values())}/5 | {pick} | {sv[ix['k1_s0.84']] - sv[ix['base256']]:+.3f} |")
# ---- E5 scale question (all stride 128)
n5 = [str(n) for n in SC[arms[0]]["e5_names"]]; T5 = {n: json.load(open(f"{O}/E5/truth/{n}.json")) for n in n5}; i5 = {n: i for i, n in enumerate(n5)}
A5 = np.array([[T5[n]["frames_n"][i]["AP"] for i in okf] for n in n5]); u, s, b = i5["custom:gain=0.5,stride=128"], i5["custom:gain=0.5,stride=128,scale=0.84"], i5["base128"]
P(); P(f"## E5, the scale 0.84 question (stride 128, {len(okf)} frames). Labels prefer the unscaled gain-0.5 map in {(A5[u] > A5[s]).sum()}/{len(okf)} frames (mean AP {A5[u].mean():.4f} vs {A5[s].mean():.4f}); gain 0.5 beats default in {(A5[u] > A5[b]).sum()}/{len(okf)}")
P("| arm | frames preferring unscaled | mean score unscaled / scaled | frames preferring gain 0.5 over default | pick among stride-128 maps | regret of pick |"); P("|---|---|---|---|---|---|")
s128 = [n for n in n5 if "stride=128" in n or n == "base128"]
for a in arms:
    E5 = SC[a]["e5"][:, okf]; m = E5.mean(1); pk = s128[int(np.argmax([m[i5[n]] for n in s128]))]
    P(f"| {a} | {(E5[u] > E5[s]).sum()}/{len(okf)} | {m[u]:.2f} / {m[s]:.2f} | {(E5[u] > E5[b]).sum()}/{len(okf)} | {pk} | {max(A5[i5[n]].mean() for n in s128) - A5[i5[pk]].mean():.4f} |")
# ---- E6
n6 = [str(n) for n in SC[arms[0]]["e6_names"]]; keep = [i for i, n in enumerate(n6) if os.path.exists(f"{O}/E6/truth/{n}.json")]; n6 = [n6[i] for i in keep]
T6 = {n: json.load(open(f"{O}/E6/truth/{n}.json")) for n in n6}; A6 = np.array([[f["ap"] for f in T6[n]["frames"]] for n in n6]); a6 = A6.mean(1); i6 = {n: i for i, n in enumerate(n6)}
fr = json.load(open(f"{O}/L3/frames.json")); scroll = np.array([("0814" if "814" in f["seg"] else "0841" if "841" in f["seg"] else "0009B") for f in fr])
K6 = {k: ["base"] + [n for n in n6 if n.startswith(p)] for k, p in (("K1 scale", "k1_"), ("K2 depth", "k2_"), ("K4 gamma", "k4_"), ("K5 weight noise", "k5_"), ("K6 stride", "k6_"))}
P(); P(f"## E6, three other scrolls ({len(n6)} settings, {A6.shape[1]} frames; maps are blobs). Same gate")
P("| arm | concordance (pairs) | " + " | ".join(f"regret {k}" for k in K6) + " | knobs <= 0.01 | 0814 / 0841 / 0009B | frames preferring s0.5 over base (labels: %d/48) | s0.84 over base (labels: %d/48) | mean base score |" % ((A6[i6["k1_s0.5"]] > A6[i6["base"]]).sum(), (A6[i6["k1_s0.84"]] > A6[i6["base"]]).sum())); P("|---|---|" + "---|" * len(K6) + "---|---|---|---|---|")
for a in arms:
    E6 = SC[a]["e6"][keep]; sv = E6.mean(1); c, t = conc(sv, a6); rg = {k: regret([i6[n] for n in v], sv, a6) for k, v in K6.items()}
    ps = " / ".join(f"{conc(E6[:, scroll == s_].mean(1), A6[:, scroll == s_].mean(1))[0]:.2f}" for s_ in ("0814", "0841", "0009B"))
    P(f"| {a} | {c:.3f} ({t}) | " + " | ".join(f"{rg[k]:.4f}" for k in K6) + f" | {sum(v <= 0.01 for v in rg.values())}/5 | {ps} | {(E6[i6['k1_s0.5']] > E6[i6['base']]).sum()}/48 | {(E6[i6['k1_s0.84']] > E6[i6['base']]).sum()}/48 | {sv[i6['base']]:+.2f} |")
open(f"{O}/HW/results_hw.md", "w").write("\n".join(L) + "\n")
