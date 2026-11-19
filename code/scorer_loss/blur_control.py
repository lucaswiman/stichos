"""Control suggested by the weave investigation: a plain Gaussian blur of a weak model's ink map raises its label AP a lot.
So: how much of each adaptation's gain is left when both the starting map and the adapted map get the best blur?
Label AP per half (Scroll 1 regions; same pixel sample as a2_eval) and mean over the 24 held-out frames (other scrolls),
for blur sigma 0, 4, 8, 16, 32 px at the maps' ~9.6 um/px (0, 40, 80, 150, 300 um)."""
import sys, os, json, numpy as np, cv2
from sklearn.metrics import average_precision_score
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"; SIG = [0, 4, 8, 16, 32]; out = []; P_ = lambda s="": (out.append(s), print(s, flush=True))
def blur(P, s): return P if s == 0 else cv2.GaussianBlur(P, (0, 0), s)
def ap_half(P, ink, sup, c0, c1):
    Ph, ih, sh = P[:, c0:c1], ink[:, c0:c1], sup[:, c0:c1]; idx = np.flatnonzero(sh.ravel()); idx = np.random.default_rng(0).choice(idx, min(len(idx), 400000), replace=False); return average_precision_score(ih.ravel()[idx] > 0, Ph.ravel()[idx])
for reg, A, lab in (("Scroll 1 region 1", f"{S}/A2", f"{S}/pilot/s1_ds4_lab.npz"), ("Scroll 1 region 2", f"{S}/A2_r2", f"{S}/pilot_r2/s1_ds4_lab.npz")):
    L = np.load(lab); ink, sup = L["ink"], L["sup"]; P_(f"## {reg}: label AP of the UNTOUCHED (right) half after blurring the map"); P_("| map (step 100) | " + " | ".join(f"sigma {s}" for s in SIG) + " | best | gain over the starting map, both unblurred | gain, both at their best blur |"); P_("|---|" + "---|" * (len(SIG) + 3))
    base = None
    for run, name in (("none", "weak model, before"), ("i5_s0_cons", "Idea 5 + coarse agreement, seed 0"), ("i5_s1_cons", "same, seed 1"), ("i5_s2_cons", "same, seed 2"), ("i5_s3_cons", "same, seed 3"), ("i5_s1", "Idea 5 gradient, seed 1"), ("pl_s0", "pseudo-labels, seed 0"), ("pl_s1", "pseudo-labels, seed 1"), ("oracle_s0", "real labels")):
        f = f"{A}/{run}/map{'000' if run == 'none' else '100'}.npy"
        if not os.path.exists(f): continue
        P = np.load(f).astype(np.float32); v = [ap_half(blur(P, s), ink, sup, 1536, 3072) for s in SIG]
        if base is None: base = v
        P_(f"| {name} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {max(v):.3f} | {v[0] - base[0]:+.3f} | {max(v) - max(base):+.3f} |")
    P_()
sys.path.insert(0, f"{R}/code/scoring_eval"); from l3_score import truth
L3O = f"{R}/outputs/scoring_eval/L3"; FR = json.load(open(f"{L3O}/frames.json")); LAB = np.load(f"{L3O}/frame_lab.npy"); IDX = [sum(1 for g in FR[:i] if g["seg"] == f["seg"]) for i, f in enumerate(FR)]; HOLD = [i for i in range(48) if IDX[i] % 2 == 1]
P_("## Three other scrolls: mean label AP of the 24 held-out frames after blurring the map"); P_("| map (step 100) | " + " | ".join(f"sigma {s}" for s in SIG) + " | best | gain, both unblurred | gain, both at their best blur |"); P_("|---|" + "---|" * (len(SIG) + 3)); base = None
for run, name in (("src", "public model, before"), ("i5cons_s2", "Idea 5 + coarse agreement, seed 2"), ("i5cons_s3", "same, seed 3"), ("pl_s0", "pseudo-labels, seed 0"), ("pl_s1", "pseudo-labels, seed 1")):
    f = f"{S}/A3/map_src.npy" if run == "src" else f"{S}/A3/{run}/map100.npy"
    if not os.path.exists(f): continue
    P = np.load(f).astype(np.float32); v = [float(np.mean([truth(blur(P[i], s), LAB[i])["ap"] for i in HOLD])) for s in SIG]
    if base is None: base = v
    P_(f"| {name} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {max(v):.3f} | {v[0] - base[0]:+.3f} | {max(v) - max(base):+.3f} |")
open(f"{S}/blur_control.md", "w").write("\n".join(out) + "\n")
