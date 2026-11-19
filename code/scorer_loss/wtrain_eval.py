"""Does training the weak ink model on fibre-filtered CT help? Models: unfiltered (seeds 0, 1) vs ridge-filtered (seeds 0, 1), same data,
same recipe (HybridInk from scratch, 1200 steps, three other scrolls). Each model is evaluated with the input treatment it was trained on
(and, for reference, the other one):
  - in domain: 48 held-out frames of the three other scrolls (mean label AP)
  - transfer:  two 3 cm regions of Scroll 1, which no model was trained on (label AP per half, raw and after a 0.15 mm blur of the map)"""
import sys, os, json, numpy as np, cv2, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
from a3_common import regions, eval_maps, metrics
import ct_prefilter_lib as PF
from sklearn.metrics import average_precision_score
CK = f"{R}/outputs/scoring_eval/L3/ckpt"; MODELS = [("unfiltered, seed 0", f"{CK}/main/step01200.pt", "none"), ("unfiltered, seed 1", f"{CK}/main_s1/step01200.pt", "none"), ("fibre-filtered, seed 0", f"{CK}/main_ridge_s0/step01200.pt", "ridge"), ("fibre-filtered, seed 1", f"{CK}/main_ridge_s1/step01200.pt", "ridge")]
def load(p):
    m = teacher_model.HybridInk(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); return m.cuda().eval()
S1 = {}
for reg, pd in (("region 1", f"{OUT}/pilot"), ("region 2", f"{OUT}/pilot_r2")):
    ct = np.ascontiguousarray(np.load(f"{pd}/s1_ds4_16pl.npy", mmap_mode="r")); L = np.load(f"{pd}/s1_ds4_lab.npz"); S1[reg] = dict(ink=L["ink"], sup=L["sup"], ct={"none": ct, "ridge": PF.filt_ct(ct, "ridge", tilt=2.0)})
regs = {"none": np.asarray(regions())}; regs["ridge"] = np.stack([PF.ridge_auto(r) for r in regs["none"]])
def ap_half(P, ink, sup, c0, c1):
    Ph, ih, sh = P[:, c0:c1], ink[:, c0:c1], sup[:, c0:c1]; idx = np.flatnonzero(sh.ravel()); idx = np.random.default_rng(0).choice(idx, min(len(idx), 400000), replace=False); return average_precision_score(ih.ravel()[idx] > 0, Ph.ravel()[idx])
out = []; P_ = lambda s="": (out.append(s), print(s, flush=True)); res = {}
P_("| model (trained on) | input at test time | other scrolls, 48 held-out frames | Scroll 1 region 1, left / right | region 1 after 0.15 mm blur | Scroll 1 region 2, left / right | region 2 after 0.15 mm blur |"); P_("|---|---|---|---|---|---|---|")
for name, path, own in MODELS:
    if not os.path.exists(path): continue
    m = load(path)
    for inp in ([own] + [k for k in ("none", "ridge") if k != own]):
        a = float(np.mean(metrics(eval_maps(m, regs[inp])))); cells = []
        for reg in ("region 1", "region 2"):
            d = S1[reg]; P = full_map(m, to_vol(d["ct"][inp])).astype(np.float32); B = cv2.GaussianBlur(P, (0, 0), 16)
            cells += [f"{ap_half(P, d['ink'], d['sup'], 0, 1536):.3f} / {ap_half(P, d['ink'], d['sup'], 1536, 3072):.3f}", f"{ap_half(B, d['ink'], d['sup'], 0, 1536):.3f} / {ap_half(B, d['ink'], d['sup'], 1536, 3072):.3f}"]
        P_(f"| {name} | {'fibre-filtered' if inp == 'ridge' else 'unfiltered'}{'' if inp == own else ' (mismatched)'} | {a:.4f} | " + " | ".join(cells) + " |")
open(f"{OUT}/wtrain_results.md", "w").write("\n".join(out) + "\n")
