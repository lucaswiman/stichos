"""Input preprocessing test (user idea, 2026-11-18): remove fibre-scale structure from the CT BEFORE the ink model sees it, with no retraining,
and measure the label AP of the resulting ink map. Filters are applied in-plane to every CT depth plane (9.6 um/px):
  none        unfiltered
  ridge       fibre ridges only: the two axis wedges (+-5 deg) at periods < 170 um pulled down to the off-axis level
  ridge0      fibre ridges removed entirely (wedge gain 0)
  ridge45     same as ridge0 with the wedges rotated 45 degrees (control: removes the same shape of spectrum off the fibre axes)
  low2        isotropic low-pass, sigma 2 px (19 um): removes most structure at fibre scale (periods under ~70 um) in every direction
  low5        isotropic low-pass, sigma 5 px (48 um): removes most structure under ~170 um
usage: ct_prefilter.py r1|r2|a3  -> outputs/scorer_loss/ct_prefilter_<testbed>.md"""
import sys, os, json, numpy as np, cv2, torch
T = sys.argv[1]
if T == "r2": os.environ["A2_REGION"] = "r2"
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/weave")
from a2_common import *
import weave_index as WI, notch as NT
from sklearn.metrics import average_precision_score
def filt_plane(x, kind, tilt):
    x = x.astype(np.float32)
    if kind == "none": return x
    if kind.startswith("low"): return cv2.GaussianBlur(x, (0, 0), float(kind[3:]), borderType=cv2.BORDER_REFLECT)
    if kind == "ridge": g = NT.ring_gain(x, 9.6, tilt=tilt)[0]; return NT.apply_notch(x, 9.6, g, tilt=tilt)[0]
    nr = 512; f_mm = np.arange(nr) / 512 * 1000 / 9.6; g = 1 - np.clip((f_mm - 4) / 2.0, 0, 1)          # gain 1 below 4 cycles/mm, 0 above 6
    return NT.apply_notch(x, 9.6, g, tilt=tilt + (45.0 if kind == "ridge45" else 0.0))[0]
def filt_ct(ct, kind, tilt=2.0):
    if kind == "none": return ct
    return np.stack([np.clip(np.round(filt_plane(ct[..., j], kind, tilt)), 0, 255).astype(np.uint8) for j in range(ct.shape[-1])], -1)
def fine_share(P, band=(15, 25)):
    S = WI.spectrum(P)[0]; return float((WI.get_mask(WI.T0, 9.6, band=band)[1] * S).sum() / S.sum())
KINDS = ["none", "ridge", "ridge0", "ridge45", "low2", "low5"]; out = []; P_ = lambda s="": (out.append(s), print(s, flush=True))
if T in ("r1", "r2"):
    ct, ink, sup, canon, pub = load_data(); model, tp = load_model(train=False)
    def ap_half(P, c0, c1):
        Ph, ih, sh = P[:, c0:c1], ink[:, c0:c1], sup[:, c0:c1]; idx = np.flatnonzero(sh.ravel()); idx = np.random.default_rng(0).choice(idx, min(len(idx), 400000), replace=False); return average_precision_score(ih.ravel()[idx] > 0, Ph.ravel()[idx])
    P_(f"## Scroll 1 region {T[1]}: weak model run on filtered CT (no retraining)"); P_("| CT filter | CT variance removed | label AP left / right | same after a 0.15 mm blur of the map | map variance at 40-67 um | correlation with the unfiltered map |"); P_("|---|---|---|---|---|---|"); P0 = None
    for k in KINDS:
        c = filt_ct(ct, k); rem = 0.0 if k == "none" else float(((c[..., 8].astype(np.float32) - ct[..., 8]) ** 2).mean() / ct[..., 8].astype(np.float32).var())
        P = full_map(model, to_vol(c)).astype(np.float32); P0 = P if P0 is None else P0; B = cv2.GaussianBlur(P, (0, 0), 16)
        P_(f"| {k} | {100*rem:.1f}% | {ap_half(P, 0, 1536):.3f} / {ap_half(P, 1536, 3072):.3f} | {ap_half(B, 0, 1536):.3f} / {ap_half(B, 1536, 3072):.3f} | {100*fine_share(P):.3f}% | {np.corrcoef(P[::4, ::4].ravel(), P0[::4, ::4].ravel())[0, 1]:.3f} |")
        np.save(f"{A2}/none/map_ctfilt_{k}.npy", P.astype(np.float16))
else:
    from a3_common import load_public, regions, eval_maps, metrics, HOLD, ADAPT, SCROLL
    regs = np.asarray(regions()); model, tp = load_public()
    P_("## Three other scrolls: public model run on filtered CT (no retraining), 48 frames"); P_("| CT filter | mean label AP, all 48 frames | 0814 / 0841 / 0009B | frames better than unfiltered |"); P_("|---|---|---|---|"); a0 = None
    for k in KINDS:
        rg = regs if k == "none" else np.stack([filt_ct(r, k, tilt=0.0) for r in regs]); a = np.asarray(metrics(eval_maps(model, rg))); a0 = a if a0 is None else a0
        P_(f"| {k} | {a.mean():.4f} | " + " / ".join(f"{a[[i for i in range(48) if SCROLL[i] == s]].mean():.3f}" for s in ("0814", "0841", "0009B")) + f" | {(a > a0).sum()}/48 |")
open(f"{R}/outputs/scorer_loss/ct_prefilter_{T}.md", "w").write("\n".join(out) + "\n")
