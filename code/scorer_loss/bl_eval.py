"""Bitter-lesson test: what does more read text do for the weak ink model? Evaluates checkpoints (HybridInk, 1,200 steps, same recipe) trained on
different data, with no adaptation: label AP on the 16 held-out frames of each of the three other scrolls, and agreement with the standard map
on Scroll 1 regions 1 and 2 (never in any training set here). usage: bl_eval.py   -> outputs/scorer_loss/bl_results.md"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
from a3_common import regions, eval_maps, metrics, SCROLL
import dense_lib as DL
CK = f"{R}/outputs/scoring_eval/L3/ckpt"; cache = f"{OUT}/bl_results.json"; res = json.load(open(cache)) if os.path.exists(cache) else {}
ROWS = [("three other scrolls (the weak model)", ["main", "main_s1"], ""), ("three other scrolls + Scroll 1 (7 regions)", ["main_plusS1_s0", "main_plusS1_s1"], ""), ("Scroll 1 only (7 regions)", ["S1only_s0"], ""),
        ("two other scrolls, PHerc 0814 held out", ["no0814_s0"], "0814"), ("  + Scroll 1 (9 regions)", ["no0814_plusS1_s0"], "0814"), ("two other scrolls, PHerc 0841 held out", ["no0841_s0"], "0841"), ("  + Scroll 1 (9 regions)", ["no0841_plusS1_s0"], "0841"),
        ("two other scrolls, PHerc 0009B held out", ["no0009B_s0"], "0009B"), ("  + Scroll 1 (9 regions)", ["no0009B_plusS1_s0"], "0009B")]
regs = None; S1 = None
for _, runs, _ in ROWS:
    for r in runs:
        p = f"{CK}/{r}/step01200.pt"
        if r in res or not os.path.exists(p): continue
        if regs is None: regs = np.asarray(regions()); S1 = {g: (to_vol(np.ascontiguousarray(np.load(f"{DL.pilot(g)}/s1_ds4_16pl.npy", mmap_mode="r"))), DL.Ref(g)) for g in ("r1", "r2")}
        m = teacher_model.HybridInk(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); m = m.cuda().eval(); ap = metrics(eval_maps(m, regs))
        res[r] = dict(**{s: float(np.mean([ap[i] for i in range(48) if SCROLL[i] == s])) for s in ("0814", "0841", "0009B")}, **{g: S1[g][1](full_map(m, S1[g][0]).astype(np.float32))["all"] for g in S1}); json.dump(res, open(cache, "w"), indent=1); print(r, res[r], flush=True)
out = ["| training data | runs | PHerc 0814 (label AP) | PHerc 0841 | PHerc 0009B | Scroll 1 region 1 (agreement) | Scroll 1 region 2 |", "|---|---|---|---|---|---|---|"]
for name, runs, held in ROWS:
    rr = [res[r] for r in runs if r in res]
    if rr: out.append(f"| {name} | {len(rr)} | " + " | ".join(("**%.3f**" if k == held else "%.3f") % np.mean([x[k] for x in rr]) for k in ("0814", "0841", "0009B", "r1", "r2")) + " |")
print("\n".join(out)); open(f"{OUT}/bl_results.md", "w").write("Bold = the scroll that was held out of training (zero-shot).\n" + "\n".join(out) + "\n")
