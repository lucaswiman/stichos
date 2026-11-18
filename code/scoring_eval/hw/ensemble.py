"""Simple combinations of existing scorers on the benchmark: each scorer's frame score is standardised with its mean/std over the
678 labelled windows (no map labels used), then summed. Saves per-frame scores of the base scorers to outputs/scoring_eval/HW/frame_scores.npz."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hw_model as H, bench
from bench_arms import score_S
dev = torch.device("cuda"); W, _ = bench.windows(); FS = {}
for arm in ("R192", "H192fz", "H192lo"):
    ms = H.load_arm(arm, dev); w = score_S(ms, W[None])[0]; FS[arm] = {g: (score_S(ms, bench.B(g)["S"]) - w.mean()) / w.std() for g in ("s1", "o3")}
np.savez(f"{bench.O}/frame_scores.npz", **{f"{a}_{g}": v for a, d in FS.items() for g, v in d.items()})
for name, parts in (("ens R192+H192fz", ("R192", "H192fz")), ("ens R192+H192lo", ("R192", "H192lo")), ("ens R192+H192fz+H192lo", ("R192", "H192fz", "H192lo"))):
    bench.report(name, {g: sum(FS[p][g] for p in parts) for g in ("s1", "o3")}, note="sum of window-standardised frame scores")
bench.table(["R192", "H192fz", "H192lo", "ens R192+H192fz", "ens R192+H192lo", "ens R192+H192fz+H192lo"])
