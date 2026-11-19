"""Bitter-lesson test: what does more read text do for the weak ink model? Evaluates checkpoints (HybridInk, 1,200 steps, same recipe) trained on
different data, with no adaptation: label AP on the 16 held-out frames of each of the three other scrolls, and agreement with the standard map
on Scroll 1 regions 1 and 2 (held out except in the leave-one-scroll-out rows that add Scroll 1, which train on all nine regions). usage: bl_eval.py   -> outputs/scorer_loss/bl_results.md"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
from a3_common import regions, eval_maps, metrics, SCROLL
import dense_lib as DL
CK = f"{R}/outputs/scoring_eval/L3/ckpt"; cache = f"{OUT}/bl_results.json"; res = json.load(open(cache)) if os.path.exists(cache) else {}
SD = (0, 1, 2)
ROWS = [("three other scrolls (the weak model)", ["main", "main_s1"], "", True), ("three other scrolls + Scroll 1 (7 regions)", ["main_plusS1_s0", "main_plusS1_s1"], "", True), ("Scroll 1 only (7 regions)", ["S1only_s0"], "", True)]
for X in ("0814", "0841", "0009B"):   # last field: are Scroll 1 regions 1 and 2 held out of this row's training set?
    ROWS += [(f"two other scrolls, PHerc {X} held out", [f"no{X}_s{k}" for k in SD], X, True), ("  + Scroll 1, 2 regions", [f"no{X}_plusS1r12_s{k}" for k in SD], X, False), ("  + Scroll 1, 9 regions", [f"no{X}_plusS1_s{k}" for k in SD], X, False)]
regs = None; S1 = None
for _, runs, _, _ in ROWS:
    for r in runs:
        p = f"{CK}/{r}/step01200.pt"
        if r in res or not os.path.exists(p): continue
        if regs is None: regs = np.asarray(regions()); S1 = {g: (to_vol(np.ascontiguousarray(np.load(f"{DL.pilot(g)}/s1_ds4_16pl.npy", mmap_mode="r"))), DL.Ref(g)) for g in ("r1", "r2")}
        m = teacher_model.HybridInk(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); m = m.cuda().eval(); ap = metrics(eval_maps(m, regs))
        res[r] = dict(**{s: float(np.mean([ap[i] for i in range(48) if SCROLL[i] == s])) for s in ("0814", "0841", "0009B")}, **{g: S1[g][1](full_map(m, S1[g][0]).astype(np.float32))["all"] for g in S1}); json.dump(res, open(cache, "w"), indent=1); print(r, res[r], flush=True)
out = ["| training data | runs | PHerc 0814 (label AP) | PHerc 0841 | PHerc 0009B | Scroll 1 region 1 (agreement) | Scroll 1 region 2 |", "|---|---|---|---|---|---|---|"]
def fmt(rr, k, bold): m = np.mean([x[k] for x in rr]); t = "%.3f" % m + (" (%s)" % ", ".join("%.3f" % x[k] for x in rr) if bold and len(rr) > 1 else ""); return f"**{t}**" if bold else t
for name, runs, held, s1out in ROWS:
    rr = [res[r] for r in runs if r in res]
    if rr: out.append(f"| {name} | {len(rr)} | " + " | ".join(fmt(rr, k, k == held) for k in ("0814", "0841", "0009B")) + " | " + " | ".join(fmt(rr, k, False) if s1out else "(trained on)" for k in ("r1", "r2")) + " |")
# paired gain on the held-out scroll, per seed
gl = ["", "Gain on the held-out scroll from adding Scroll 1 text (same seed, with minus without):", "", "| held-out scroll | + 2 regions, per seed | mean | + 9 regions, per seed | mean |", "|---|---|---|---|---|"]
for X in ("0814", "0841", "0009B"):
    row = [f"PHerc {X}"]
    for arm in ("plusS1r12", "plusS1"):
        g = [res[f"no{X}_{arm}_s{k}"][X] - res[f"no{X}_s{k}"][X] for k in SD if f"no{X}_{arm}_s{k}" in res and f"no{X}_s{k}" in res]; row += [", ".join("%+.3f" % x for x in g), "%+.3f" % np.mean(g) if g else ""]
    gl.append("| " + " | ".join(row) + " |")
print("\n".join(out + gl)); open(f"{OUT}/bl_results.md", "w").write("Bold = the scroll that was held out of training (zero-shot); per-seed values in brackets. Scroll 1 labels are the standard model's map.\n" + "\n".join(out + gl) + "\n")
