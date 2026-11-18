"""Whole-map measures as map scores: one number per map, compared with label AP.
Scroll 1: the 37 benchmark maps of the 3 cm crop (truth = frame-mean label AP; statistic = concordance over map pairs, as the benchmark's map column).
A2 (held out): 61 adaptation checkpoints, HOLD half of each map (truth = HOLD label AP; Spearman, and AP change at the score-picked step)."""
import sys, os, json, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import wm, bench, holdout as Ho
from e3_score import load_work
from scipy.stats import spearmanr
R = wm.R; O = f"{R}/outputs/scoring_eval"; ms = wm.load_letters(); dev = wm.dev
heads = [nn.Linear(512, 1) for _ in ms]; [h.load_state_dict(torch.load(f"{O}/HW/idea5/idea5_linear_head{f}.pt")) for f, h in enumerate(heads)]; heads = [h.to(dev) for h in heads]
def dense_i5(S):
    """Idea 5 (frozen backbone + linear head) applied convolutionally: mean over all 192 px windows (stride 32), 8 views, 5 nets."""
    tot = 0
    for v in wm.views(S):
        x = (v.repeat(1, 3, 1, 1) - 0.45) / 0.25
        for m, h in zip(ms, heads):
            f = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))))); f = F.avg_pool2d(f, 6, 1) if min(f.shape[-2:]) >= 6 else f.mean((2, 3), keepdim=True)
            tot = tot + F.conv2d(f, h.weight[:, :, None, None], h.bias).mean()
    return tot / (8 * len(ms))
@torch.no_grad()
def all_measures(P):
    S = wm.norm_map(torch.from_numpy(np.ascontiguousarray(P)).to(dev)); r = wm.measures(ms, S); return dict(evidence=float(r["evidence"]), coherence=float(r["coherence"]), conf=float(r["conf"]), conf_coherence=float(r["conf_coherence"]), idea5_whole=float(dense_i5(S)))
out = []; P_ = lambda s="": (out.append(s), print(s, flush=True))
# Scroll 1
b = bench.B("s1"); nm = bench.names("s1"); src = b["src"]; AP = b["AP"]; ok = np.isfinite(AP).all(0); apm = AP[:, ok].mean(1); M1 = []
for n, s in zip(nm, src):
    d = {"E4": f"{O}/E4/maps", "E5": f"{O}/E5/maps", "E3": f"{O}/HW/e3/maps"}[str(s)]; M1.append(all_measures(load_work(f"{d}/{n}.png")))
keys = list(M1[0]); FS = np.load(f"{O}/HW/idea5/idea5_linear_scores.npz")["s1"][:, ok].mean(1)
P_("## Scroll 1, 37 maps of the 3 cm crop: concordance with frame-mean label AP (map pairs differing by >= 0.01 AP)"); P_("| measure | concordance | E4-only concordance | Spearman |"); P_("|---|---|---|---|")
e4 = src == "E4"
for k, v in [("Idea 5, averaged 1 cm frames (reference)", FS)] + [(k, np.array([m[k] for m in M1])) for k in keys]:
    P_(f"| {k} | {bench.conc(v, apm)[0]:.3f} | {bench.conc(v[e4], apm[e4])[0]:.3f} | {spearmanr(v, apm).correlation:+.3f} |")
# A2 held-out
FR = None; S2, ap2, key2 = [], [], []
for d in sorted(glob.glob(f"{R}/outputs/scorer_loss/A2/*/eval.json")):
    a = os.path.basename(os.path.dirname(d)); e = json.load(open(d))
    for k in sorted((k for k in e if k.isdigit()), key=int):
        f = f"{R}/outputs/scorer_loss/A2/{a}/map{int(k):03d}.npy"
        if not os.path.exists(f) or (k == "0" and a != "none") or a.startswith("i5"): continue
        P = np.load(f).astype(np.float32)[:, 1536:]; S2.append(all_measures(cv2.resize(P, (281, 562), interpolation=cv2.INTER_AREA))); ap2.append(e[k]["HOLD"]["AP"]); key2.append((a, int(k)))
ap2 = np.array(ap2); P_(); P_(f"## Held out: {len(ap2)} adaptation checkpoints of a weak model on Scroll 1 (HOLD half, 1.5 x 3 cm)"); P_("| measure | Spearman with label AP | mean AP change at score-picked step (best possible) | runs where the pick loses > 0.01 AP (of 13) |"); P_("|---|---|---|---|")
for k in keys:
    v = np.array([m[k] for m in S2]); rho, sel, orc, bad = Ho.a2_stats(v, ap2, key2); P_(f"| {k} | {rho:+.3f} | {sel:+.3f} ({orc:+.3f}) | {bad} |")
json.dump(dict(s1=dict(names=nm, ap=apm.tolist(), m=M1), a2=dict(key=key2, ap=ap2.tolist(), m=S2)), open(f"{O}/HW/wholemap/measures.json", "w")); open(f"{O}/HW/wholemap/results.md", "w").write("\n".join(out) + "\n")
