"""E5 analysis (pre-registered gate). Pick/gain curve from stageA.json / stageC_pick.json; truth from E5/truth."""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E5"; rng = np.random.default_rng(0)
A = json.load(open(f"{O}/stageA.json")); C = json.load(open(f"{O}/stageC_pick.json"))
TR = lambda n: json.load(open(f"{O}/truth/{n}.json")); SC = lambda n: json.load(open(f"{O}/scores/{n}.json"))["n"]
okf = [r["frame"] for r in TR("base128")["frames_n"] if r["ok"]]
def apv(n): t = TR(n)["frames_n"]; return np.array([t[i]["AP"] for i in okf])
def d2(n, b): return float(np.mean([r[f"D2_{b}"] for r in SC(n)]))
blocks = []
for a in range(5):
    for b in range(5): blocks.append([k for k, f in enumerate(okf) if a <= f // 8 < a + 4 and b <= f % 8 < b + 4])
W = []
for _ in range(2000):
    w = np.zeros(len(okf))
    for bi in rng.integers(0, 25, 4):
        for k in blocks[bi]: w[k] += 1
    if w.sum() > 0: W.append(w)
lines = []; P = lambda s="": (lines.append(s), print(s))
gname = lambda g: "base256" if float(g) == 1.0 else ("k4_g%s" % g if float(g) in (0.6, 0.8, 1.25, 1.6) else f"custom:gain={g}")
P("# E5 label-free tuning results"); P()
cur = {float(g): v for g, v in A["curve"].items()}; gains = sorted(cur)
P(f"Stage A (stride 256, D2 on all 64 frames): g* (D2 blur 0) = {A['g_star']}, g** (blur 5.12) = {A['g_star2']}")
P("\n## Gain curve (stride 256)"); P("| gain | D2 blur0 (64 fr) | D2 blur5.12 | AP pooled | AP frame-mean (48 fr) | ink3d r |"); P("|---|---|---|---|---|---|")
rows = {}
for g in gains:
    n = gname(g); t = TR(n); rows[g] = (cur[g][0], cur[g][1], t["AP"], apv(n).mean(), t["ink3d_r"]); P(f"| {g} | {cur[g][0]:.3f} | {cur[g][1]:.3f} | {t['AP']:.4f} | {rows[g][3]:.4f} | {t['ink3d_r']:.4f} |")
pk = lambda j: gains[int(np.argmax([rows[g][j] for g in gains]))]
P(f"\nPeaks: D2_0 at gain {pk(0)}, D2_5.12 at {pk(1)}, pooled AP at {pk(2)}, frame-mean AP at {pk(3)}, ink3d r at {pk(4)}. D2_0 and pooled-AP peak at the same gain: {pk(0)==pk(2)}.")
P("\n## Stride-128 configs, Stage C pick"); P(f"Label-free pick (D2 blur0) = {C['pick0']}; blur-5.12 pick = {C['pick5']}"); P()
P("| config | D2 blur0 | D2 blur5.12 | AP pooled | AP frame-mean | ink3d r | dAP_pooled vs base128 | dAP frame-mean vs base128 [block-bootstrap 95% CI] |"); P("|---|---|---|---|---|---|---|---|")
s128 = ["base128"] + C["stageB"]; b0 = apv("base128"); res = {}
for n in s128:
    t = TR(n); a = apv(n); d = a - b0; bs = np.array([(d * w).sum() / w.sum() for w in W]); ci = np.percentile(bs, [2.5, 97.5])
    res[n] = (t["AP"], a.mean(), ci, t["AP"] - TR("base128")["AP"], d.mean())
    P(f"| {n}{' (PICK)' if n==C['pick0'] else ''}{' (pick5.12)' if n==C['pick5'] else ''} | {C['d2_0'][n]:.3f} | {C['d2_5'][n]:.3f} | {t['AP']:.4f} | {a.mean():.4f} | {t['ink3d_r']:.4f} | {res[n][3]:+.4f} | {d.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] |")
p = C["pick0"]; dp, dm, ci = res[p][3], res[p][4], res[p][2]
gate = "PASS" if (dp >= 0.005 and ci[0] > 0) else ("FAIL" if dp < -0.005 else "NEUTRAL")
if p == "base128": gate = "NEUTRAL (pick = base128 itself)"
P(f"\n**GATE (D2 blur0 pick = {p}): {gate}** (pooled dAP {dp:+.4f}, frame-mean dAP {dm:+.4f}, CI [{ci[0]:+.4f},{ci[1]:+.4f}])")
p5 = C["pick5"]; P(f"Blur-5.12 pick = {p5}: pooled dAP {res[p5][3]:+.4f}, frame-mean dAP {res[p5][4]:+.4f} CI [{res[p5][2][0]:+.4f},{res[p5][2][1]:+.4f}]")
allc = {n: TR(n)["AP"] for n in s128}; best = max(allc, key=allc.get)
P(f"Regret of the pick vs label-best stride-128 config ({best}, pooled AP {allc[best]:.4f}): {allc[best]-allc[p]:.4f}")
allm = [os.path.basename(f)[:-5] for f in os.popen(f"ls {O}/truth/*.json").read().split()]
ab = max(allm, key=lambda n: TR(n)["AP"]); P(f"Label-best among ALL maps in E5 (any stride): {ab} {TR(ab)['AP']:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(gains)); a1 = ax[0]; a1.plot(gains, [rows[g][0] for g in gains], "o-", c="tab:blue", label="D2 blur0"); a1.set_xscale("log"); a1.set_xlabel("gain (stride 256)"); a1.set_ylabel("mean D2 logit", color="tab:blue")
a2 = a1.twinx(); a2.plot(gains, [rows[g][2] for g in gains], "s-", c="tab:red", label="pooled AP"); a2.set_ylabel("pooled label AP", color="tab:red"); a1.set_title("Gain curve")
ax[1].bar(range(len(s128)), [res[n][0] for n in s128], color=["k" if n == "base128" else "tab:green" for n in s128]); ax[1].set_xticks(range(len(s128))); ax[1].set_xticklabels([n.replace("custom:", "").replace(",", "\n") for n in s128], fontsize=7)
ax[1].set_ylim(min(res[n][0] for n in s128) - 0.02, max(res[n][0] for n in s128) + 0.01); ax[1].set_title("Stride-128 pooled AP"); plt.tight_layout(); plt.savefig(f"{O}/e5_summary.png", dpi=110)
open(f"{O}/results_e5.md", "w").write("\n".join(lines))
