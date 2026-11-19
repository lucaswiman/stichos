"""Removing the weave at the scale where it actually is. The CT's weave lattice (fibre strips and the crossing of the two fibre layers) sits at
periods of 0.3-1.5 mm: 42-52% of the CT variance, 56-61% of it on the fibre axes. The earlier fibre filter acted below 0.2 mm and left that
lattice untouched (weave images correlate 1.000 before and after). A directional filter cannot be used at 0.3-1.5 mm, because strokes have the
same scale and run along the same axes. But the ink signal itself is fine-scale (low-passing the CT destroys detection), so the opposite
filter is tried here: subtract a Gaussian-blurred copy of each plane (high-pass), which removes the coarse brightness lattice and keeps the
fine structure. Inference only, no retraining. For the starting model and for adapted weights (good and collapsed runs), on both regions:
agreement with the standard map (dense yardstick), label AP, and the weave-copy index of the output against the ORIGINAL CT's weave images.
usage: A2_REGION=[|r2] ct_highpass.py"""
import sys, os, json, numpy as np, cv2, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
import ct_prefilter_lib as PF, weave_copy as WC
from sklearn.metrics import average_precision_score
ct, ink, sup, canon, pub = load_data(); model, tp = load_model(train=False); base = {n: p.detach().clone() for n, p in tp}; Cb = cv2.GaussianBlur(canon, (0, 0), 10); W = WC.weave_images(ct)
def ap_half(P, c0, c1):
    idx = np.flatnonzero(sup[:, c0:c1].ravel()); idx = np.random.default_rng(0).choice(idx, min(len(idx), 400000), replace=False); return average_precision_score(ink[:, c0:c1].ravel()[idx] > 0, P[:, c0:c1].ravel()[idx])
def dense(P): Pb = cv2.GaussianBlur(P, (0, 0), 10); return float(np.mean([[np.corrcoef(Pb[y:y + 512, x:x + 512].ravel()[::7], Cb[y:y + 512, x:x + 512].ravel()[::7])[0, 1] for x in range(0, 3072, 512)] for y in range(0, 3072, 512)]))
WTS = [("starting model", None)] + ([("good run (Idea 5, seed 1)", f"{A2}/i5_s1/step100.pt"), ("collapsed run (Idea 5, seed 3)", f"{A2}/i5_s3/step100.pt"), ("real labels", f"{A2}/oracle_s0/step100.pt")] if not REG else [("collapsed run (Idea 5, seed 0)", f"{A2}/i5_s0/step100.pt"), ("collapsed run (Idea 5, seed 1)", f"{A2}/i5_s1/step100.pt"), ("real labels from region 1", f"{OUT}/A2/oracle_s0/step100.pt")])
out = []; P_ = lambda s: (out.append(s), print(s, flush=True)); P_(f"Region {'2' if REG else '1'}. Each cell: agreement with the standard map / label AP left, right / weave-copy index of the output."); KINDS = ["none", "high32", "high16", "high8"]
P_("| weights | " + " | ".join({"none": "CT unfiltered", "high32": "coarser than ~0.3 mm removed", "high16": "coarser than ~0.15 mm removed", "high8": "coarser than ~0.08 mm removed"}[k] for k in KINDS) + " |"); P_("|---|" + "---|" * len(KINDS))
vols = {k: to_vol(PF.filt_ct(ct, k)) for k in KINDS}
for name, f in WTS:
    sd = None if f is None else torch.load(f, map_location="cpu")
    for n, p in tp: p.data.copy_(base[n] if sd is None else sd[n].to(p.device))
    cells = []
    for k in KINDS: P = full_map(model, vols[k]).astype(np.float32); cells.append(f"{dense(P):.3f} / {ap_half(P, 0, 1536):.3f}, {ap_half(P, 1536, 3072):.3f} / {WC.index(P, W)[0]:.3f}")
    P_(f"| {name} | " + " | ".join(cells) + " |")
open(f"{OUT}/ct_highpass_{'r2' if REG else 'r1'}.md", "w").write("\n".join(out) + "\n")
