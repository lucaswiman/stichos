"""Out-of-sample check of the weave-copy index (weave_copy.py) on the three other scrolls (A3 runs; truth = label AP of the 24 held-out frames).
The index and the penalty weight (Idea 5 - 5 x excess index) were fixed on the Scroll 1 regions. Per checkpoint: mean over the HOLD frames of
each frame's index (largest |corr| between the frame's map and the 12 weave images of its CT)."""
import sys, os, json, glob, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import weave_copy as WC
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss/A3"; L3O = "/home/lucaswiman/personal/scrollprize/outputs/scoring_eval/L3"; ST = [0, 10, 25, 50, 100]
FR = json.load(open(f"{L3O}/frames.json")); IDX = [sum(1 for g in FR[:i] if g["seg"] == f["seg"]) for i, f in enumerate(FR)]; HOLD = [i for i in range(48) if IDX[i] % 2 == 1]
regs = np.load("/tmp/claude-1000/-home-lucaswiman-personal-scrollprize/a6958616-0678-4e14-9e73-9c0207e21910/scratchpad/regs.npy", mmap_mode="r"); VAL = np.load(f"{L3O}/frame_valid.npy")
W = {i: WC.weave_images(np.asarray(regs[i]), sub=4)[:, 16:272, 16:272] for i in HOLD}
def idx(P):
    out = []
    for i in HOLD:
        m = VAL[i][::4, ::4] > 0; p = P[i][::4, ::4].astype(np.float32)
        if m.mean() < 0.5: continue
        p = (p - p[m].mean()) / (p[m].std() + 1e-6); w = W[i]; c = [abs(float((((w[j] - w[j][m].mean()) / (w[j][m].std() + 1e-6)) * p)[m].mean())) for j in range(len(w))]; out.append(max(c))
    return float(np.mean(out))
stop = json.load(open(f"{S}/stopping.json")); rows = []; out = []; P_ = lambda s="": (out.append(s), print(s, flush=True)); wj = json.load(open(f"{S}/weave.json")) if os.path.exists(f"{S}/weave.json") else {}
for r, v in stop.items():
    if r not in wj: wj[r] = [idx(np.load(f"{S}/{r}/map{k:03d}.npy")) for k in ST]
    for j, k in enumerate(ST): rows.append((r, k, v["ap"][j] - v["ap"][0], wj[r][j], v["sel"]["Idea 5"][j], v["sel"]["current scorer"][j]))
json.dump(wj, open(f"{S}/weave.json", "w"))
rr = [x for x in rows if x[1] > 0]; tr, w, s5, sc = (np.array([x[i] for x in rr]) for i in (2, 3, 4, 5)); w0 = rows[0][3]; col = tr < -0.05
P_(f"**three other scrolls: {len(rr)} checkpoints of {len(stop)} runs** (label-AP change of the held-out frames from {tr.min():+.3f} to {tr.max():+.3f}); weave-copy index of the starting maps {w0:.3f}")
P_(f"index: degraded checkpoints (AP change < -0.05, n={int(col.sum())}) median {np.median(w[col]) if col.any() else float('nan'):.3f}; others (n={int((~col).sum())}) median {np.median(w[~col]):.3f}, 90th pct {np.percentile(w[~col], 90):.3f}")
P_(f"Spearman with the AP change: index alone {spearmanr(-w, tr)[0]:+.3f}; Idea 5 {spearmanr(s5, tr)[0]:+.3f}; Idea 5 - 5 x excess index {spearmanr(s5 - 5 * np.maximum(w - w0, 0), tr)[0]:+.3f}; current scorer {spearmanr(sc, tr)[0]:+.3f}; current scorer - 5 x excess {spearmanr(sc - 5 * np.maximum(w - w0, 0), tr)[0]:+.3f}")
def pick(v): b = int(np.argmax(v[1:])) + 1; return b if v[b] > v[0] else 0
for name, f in (("Idea 5", lambda v, wv: np.array(v["sel"]["Idea 5"])), ("Idea 5 - 5 x excess index", lambda v, wv: np.array(v["sel"]["Idea 5"]) - 5 * np.maximum(np.array(wv) - wv[0], 0))):
    d = [v["ap"][pick(f(v, wj[r]))] - v["ap"][0] for r, v in stop.items()]; P_(f"step picked by {name}: mean AP change {np.mean(d):+.3f}; runs where the pick loses > 0.01: {sum(x < -0.01 for x in d)} / {len(d)} (always step 100: {np.mean([v['ap'][4] - v['ap'][0] for v in stop.values()]):+.3f}; best possible {np.mean([max(v['ap']) - v['ap'][0] for v in stop.values()]):+.3f})")
P_("| run | AP change at 10/25/50/100 | index at 0/10/25/50/100 |"); P_("|---|---|---|")
for r, v in stop.items(): P_(f"| {r} | " + " ".join(f"{x - v['ap'][0]:+.3f}" for x in v["ap"][1:]) + " | " + " ".join(f"{x:.3f}" for x in wj[r]) + " |")
open(f"{S}/weave_copy_a3.md", "w").write("\n".join(out) + "\n")
