"""Cross-application: weights adapted on one Scroll 1 region are run on the other. Separates 'the gradient found nothing useful on region 2'
from 'region 2 cannot be improved by this small set of weights'. usage: A2_REGION=[|r2] why_cross.py   (the region the maps are computed ON)
Measures: label AP per half, and mean per-tile agreement with the standard model's map (dense; all 36 tiles)."""
import sys, os, json, numpy as np, cv2, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
from sklearn.metrics import average_precision_score
ON = "region 2" if REG else "region 1"; SRC = {"region 1": f"{OUT}/A2", "region 2": f"{OUT}/A2_r2"}
ct, ink, sup, canon, pub = load_data(); v = to_vol(ct); model, tp = load_model(train=False); base = {n: p.detach().clone() for n, p in tp}; bl = lambda x: cv2.GaussianBlur(x, (0, 0), 10); Cb = bl(canon)
def ap_half(P, c0, c1):
    idx = np.flatnonzero(sup[:, c0:c1].ravel()); idx = np.random.default_rng(0).choice(idx, min(len(idx), 400000), replace=False); return average_precision_score(ink[:, c0:c1].ravel()[idx] > 0, P[:, c0:c1].ravel()[idx])
def dense(P):
    Pb = bl(P); t = np.array([[np.corrcoef(Pb[y:y + 512, x:x + 512].ravel()[::7], Cb[y:y + 512, x:x + 512].ravel()[::7])[0, 1] for x in range(0, 3072, 512)] for y in range(0, 3072, 512)]); return t
def run(sd):
    for n, p in tp: p.data.copy_(base[n] if sd is None else sd[n].to(p.device))
    P = full_map(model, v).astype(np.float32); t = dense(P); return dict(ap_l=ap_half(P, 0, 1536), ap_r=ap_half(P, 1536, 3072), d_l=float(t[:, :3].mean()), d_r=float(t[:, 3:].mean()), tiles=t)
r0 = run(None); res = {}; out = []; P_ = lambda s: (out.append(s), print(s, flush=True))
P_(f"Maps computed on {ON}. Start: label AP left {r0['ap_l']:.3f} right {r0['ap_r']:.3f}; agreement with the standard map left {r0['d_l']:.3f} right {r0['d_r']:.3f}")
P_("| weights adapted with | on | runs | label AP change, left / right | agreement with standard map, change left / right | tiles better / worse (of 36) |"); P_("|---|---|---|---|---|---|")
for name, rs in (("real labels", ["oracle_s0"]), ("Idea 5 + coarse agreement", [f"i5_s{s}_cons" for s in range(4)]), ("Idea 5, no anchor", ["i5_s0", "i5_s1", "i5_s2"]), ("pseudo-labels", ["pl_s0", "pl_s1"])):
    for src in ("region 1", "region 2"):
        rr = [run(torch.load(f"{SRC[src]}/{r}/step100.pt", map_location="cpu")) for r in rs if os.path.exists(f"{SRC[src]}/{r}/step100.pt")]
        if not rr: continue
        dt = np.mean([x["tiles"] - r0["tiles"] for x in rr], 0)
        P_(f"| {name} | {src}{' (same region)' if src == ON else ' (other region)'} | {len(rr)} | {np.mean([x['ap_l'] - r0['ap_l'] for x in rr]):+.3f} / {np.mean([x['ap_r'] - r0['ap_r'] for x in rr]):+.3f} | {np.mean([x['d_l'] - r0['d_l'] for x in rr]):+.3f} / {np.mean([x['d_r'] - r0['d_r'] for x in rr]):+.3f} | {int((dt > 0.01).sum())} / {int((dt < -0.01).sum())} |")
open(f"{OUT}/why_cross_{'r2' if REG else 'r1'}.md", "w").write("\n".join(out) + "\n")
