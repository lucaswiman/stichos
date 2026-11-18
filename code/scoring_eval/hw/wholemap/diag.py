"""Diagnostic: does the frozen letter classifier show an orientation preference over a whole real map? Prints per-orientation letter evidence."""
import sys, os, numpy as np, torch, torch.nn.functional as F, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import wm
from e3_score import load_work
R = wm.R; ms = wm.load_letters(); O = f"{R}/outputs/scoring_eval"
def show(name, P):
    with torch.no_grad(): r = wm.measures(ms, wm.norm_map(torch.from_numpy(P).to(wm.dev)))
    print(f"{name:34s} size {P.shape}  evidence by orientation " + " ".join(f"{x:.3f}" for x in r["ev"].tolist()) + f"  | best-minus-mean {float(r['ev'].max() - r['ev'].mean()):.4f}  conf best-minus-mean {float(r['cf'].max() - r['cf'].mean()):.4f}", flush=True)
for n in ("base128", "k4_g0.6", "k1_s0.84", "k5__wsig=0.2__wseed=1", "k1_s0.5", "k2_d0.5", "k3a_rev", "k3b_mirror", "k3c_rot90"): show("Scroll 1 crop " + n, load_work(f"{O}/E4/maps/{n}.png"))
show("Scroll 1 crop noisy input 40", load_work(f"{O}/E3/pred_noise40.png"))
P = load_work(f"{O}/E4/maps/base128.png"); rng = np.random.default_rng(0); b = P[:560, :560].reshape(35, 16, 35, 16).swapaxes(1, 2).reshape(-1, 16, 16); show("  same, 16 px blocks shuffled", b[rng.permutation(len(b))].reshape(35, 35, 16, 16).swapaxes(1, 2).reshape(560, 560))
sc = 9.6 / 52.5
for f, n in (("off_ds4", "whole segment, official map"), ("p1_ds4", "whole segment, 1.129 um-scan map"), ("ink3d_L0", "whole segment, 3-D ink model")):
    a = np.load(f"{O}/T1/{f}.npy"); show(n, cv2.resize(a, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA).astype(np.float32) / 255)
A2 = f"{R}/outputs/scorer_loss/A2"
for a, k in (("none", 0), ("oracle_s0", 100), ("pl_s1", 25), ("d3_s1", 100), ("ent_s0", 100)):
    show(f"weak model on Scroll 1: {a} step {k}", cv2.resize(np.load(f"{A2}/{a}/map{k:03d}.npy").astype(np.float32), (562, 562), interpolation=cv2.INTER_AREA))
