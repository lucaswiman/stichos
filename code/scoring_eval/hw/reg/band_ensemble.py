"""Combine Idea 5 (letter-scale handwriting evidence) with the spectral band shares of the rank map (how much of the map's structure sits
at stroke/letter scale vs speckle/weave scale). Each part is standardised with its mean/std over the 678 labelled windows, then summed."""
import sys, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/reg")
import bench, holdout as Ho
from diffuse_diag import bands
i5 = Ho.idea5_fn("idea5_linear"); W, _ = bench.windows()
def parts(S):
    b, hi, lo = bands(S); return {"i5": i5(S), "stroke": b, "fine": -hi}
w = parts(W); mu = {k: v.mean() for k, v in w.items()}; sd = {k: v.std() for k, v in w.items()}
def make(keys): return lambda S: sum((parts(S)[k] - mu[k]) / sd[k] for k in keys)
rows = []
for name, keys in (("Idea 5 + stroke-band share", ("i5", "stroke")), ("Idea 5 + low fine-band share", ("i5", "fine")), ("Idea 5 + stroke band + low fine band", ("i5", "stroke", "fine")), ("stroke band + low fine band (no handwriting model)", ("stroke", "fine"))):
    fn = make(keys); bench.report(name, {g: fn(bench.B(g)["S"].reshape(-1, 192, 192).astype(np.float32)).reshape(bench.B(g)["S"].shape[:2]) for g in ("s1", "o3")}); rows.append(Ho.evaluate(name, fn))
print(Ho.HDR); print("\n".join(rows)); bench.table(["R192", "idea5_linear"])
