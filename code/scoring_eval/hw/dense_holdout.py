"""Scorers against the dense yardstick. For every checkpoint of every Scroll 1 adaptation run (two regions) the truth is the map's agreement with
the standard model's map over all 36 tiles (code/scorer_loss/dense_eval.py); the hand labels behind the earlier 'held-out A2' check cover only
3-5 letters per half. Each scorer rates a map by its mean over 25 overlapping 1 cm frames (whole region). Reported per region:
Spearman over all checkpoints; Spearman over checkpoints that are not collapsed (truth change > -0.10); and step picking within a run
(mean truth change at the scorer-picked step; runs where the pick loses more than 0.01). No labels are used anywhere."""
import sys, os, json, glob, numpy as np, torch, torch.nn.functional as F
from scipy.stats import spearmanr
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/reg"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/gestalt")
import pages, bench, holdout as Ho
from diffuse_diag import bands
R = pages.R; S_ = f"{R}/outputs/scorer_loss"; dev = torch.device("cuda"); FR = [(y, x) for y in range(0, 2049, 512) for x in range(0, 2049, 512)]
i5 = Ho.idea5_fn("idea5_linear"); W, _ = bench.windows(); wi, wb = i5(W), bands(W)[0]
SC = {"current scorer (R192)": Ho.arm_fn("R192"), "Idea 5 (letter backbone)": i5, "Idea 5 + stroke-band share": lambda S: (i5(S) - wi.mean()) / wi.std() + (bands(S)[0] - wb.mean()) / wb.std(),
      "Idea 5 control, ImageNet backbone": Ho.idea5_fn("idea5_linear_imagenet"), "Idea 5 control, untrained backbone": Ho.idea5_fn("idea5_linear_random"), "stroke-band share alone": lambda S: bands(S)[0]}
for t_ in sys.argv[1:]: SC[t_] = Ho.idea5_fn(t_)       # extra scorers by tag (heads in outputs/scoring_eval/HW/idea5)
def frames(P):
    P = torch.from_numpy(P).to(dev); fr = torch.stack([P[y:y + 1024, x:x + 1024] for y, x in FR])[:, None]; return pages.soft_rank(F.interpolate(fr, size=192, mode="area"))[:, 0].cpu().numpy()
out = []; P_ = lambda s="": (out.append(s), print(s, flush=True)); cache = f"{R}/outputs/scoring_eval/HW/dense_holdout.json"; C = json.load(open(cache)) if os.path.exists(cache) else {}
for reg, A in (("region 1", "A2"), ("region 2", "A2_r2")):
    b = json.load(open(f"{S_}/{A}/none/dense.json"))["0"]["s10"]; t0 = (b["left"] + b["right"]) / 2; rows = []   # (run, step, truth change)
    k0 = f"{A}/none/0"
    C.setdefault(k0, {}); miss = [n for n in SC if n not in C[k0]]
    if miss: f0 = frames(np.load(f"{S_}/{A}/none/map000.npy").astype(np.float32)); C[k0].update({n: float(SC[n](f0).mean()) for n in miss})
    for d in sorted(glob.glob(f"{S_}/{A}/*/dense.json")):
        r = os.path.basename(os.path.dirname(d))
        if r == "none" or r.endswith("_avg") or r.endswith("R"): continue
        dj = json.load(open(d))
        for k in ("10", "25", "50", "100"):
            if k not in dj or not os.path.exists(f"{S_}/{A}/{r}/map{int(k):03d}.npy"): continue
            key = f"{A}/{r}/{k}"
            C.setdefault(key, {}); miss = [n for n in SC if n not in C[key]]
            if miss: fk = frames(np.load(f"{S_}/{A}/{r}/map{int(k):03d}.npy").astype(np.float32)); C[key].update({n: float(SC[n](fk).mean()) for n in miss})
            rows.append((r, int(k), (dj[k]["s10"]["left"] + dj[k]["s10"]["right"]) / 2 - t0))
    json.dump(C, open(cache, "w")); runs = sorted(set(r for r, _, _ in rows)); tr = np.array([x[2] for x in rows]); ok = tr > -0.10
    P_(f"\n**{reg}: {len(rows)} checkpoints of {len(runs)} runs** (truth change from {tr.min():+.2f} to {tr.max():+.2f}; {int((~ok).sum())} collapsed, {int((tr > 0.02).sum())} improved by more than 0.02)"); P_("| scorer | Spearman, all checkpoints | Spearman, not collapsed | mean truth change at the picked step (always step 100: %+.3f; best possible: %+.3f) | runs where the pick loses > 0.01 | runs where the pick gains > 0.01 |" % (np.mean([x[2] for x in rows if x[1] == 100]), np.mean([max(0, max(x[2] for x in rows if x[0] == r)) for r in runs]))); P_("|---|---|---|---|---|---|")
    for n in SC:
        s = np.array([C[f"{A}/{r}/{k}"][n] for r, k, _ in rows]); s0 = C[k0][n]; pk = []
        for r in runs:
            rr = [(k, t) for (r_, k, t) in rows if r_ == r]; sv = [C[f"{A}/{r}/{k}"][n] for k, _ in rr]; j = int(np.argmax(sv)); pk.append(rr[j][1] if sv[j] > s0 else 0.0)
        P_(f"| {n} | {spearmanr(s, tr)[0]:+.3f} | {spearmanr(s[ok], tr[ok])[0]:+.3f} | {np.mean(pk):+.3f} | {sum(x < -0.01 for x in pk)} / {len(runs)} | {sum(x > 0.01 for x in pk)} / {len(runs)} |")
open(f"{R}/outputs/scoring_eval/HW/dense_holdout.md", "w").write("\n".join(out) + "\n")
