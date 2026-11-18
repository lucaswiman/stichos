"""Pilot 1b: which soft-rank variant has a gradient that matches finite differences of the true (hard-rank) D2?
Variants: det = detached exact quantiles; full = exact quantiles with gradient; band = thresholds = mean of a 4%-wide quantile band (with gradient)."""
import sys, json, numpy as np, torch, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import p_common as C
from e3_score import boxes
ms = C.load_d2(); W = np.load(f"{C.R}/outputs/scoring_eval/E3/work_maps.npz"); cb, nb = boxes()
def norm(P, mode, leak=0.0):
    v = P.flatten()
    if mode == "band":
        s, _ = torch.sort(v); n = len(s); t_lo = s[int(.70 * n):int(.74 * n)].mean(); t_hi = s[int(.93 * n):int(.97 * n)].mean()
    else:
        t_lo = torch.quantile(v, .72); t_hi = torch.quantile(v, .95)
        if mode == "det": t_lo, t_hi = t_lo.detach(), t_hi.detach()
    z = (P - t_lo) / (t_hi - t_lo).clamp(min=1e-6); return z.clamp(0, 1) + leak * (z - z.detach())
rng = np.random.default_rng(0); P = W["baseline"].astype(np.float32) / 255; rows = []
for k in rng.choice(64, 12, replace=False):
    y, x, sz = nb[k]; f0 = torch.from_numpy(np.ascontiguousarray(P[y:y + sz, x:x + sz])).to(C.dev)
    g = {}
    for mode in ("det", "full", "band"):
        f = f0.clone().requires_grad_(True); g[mode], = torch.autograd.grad(C.d2_logit(ms, norm(f, mode)), f)
    for trial in range(3):
        d = torch.from_numpy(cv2.GaussianBlur(rng.standard_normal((sz, sz)).astype(np.float32), (0, 0), 2)).to(C.dev); d = d / d.abs().max(); eps = 1e-3
        fdh = (C.d2_hard(ms, (f0 + eps * d).cpu().numpy()) - C.d2_hard(ms, (f0 - eps * d).cpu().numpy())) / (2 * eps)
        with torch.no_grad(): fdb = float(C.d2_logit(ms, norm(f0 + eps * d, "band")) - C.d2_logit(ms, norm(f0 - eps * d, "band"))) / (2 * eps)
        rows.append(dict(frame=int(k), fd_hard=fdh, fd_band=fdb, **{m: float((g[m] * d).sum()) for m in g}))
    cos = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()))
    rows[-1]["cos_det_full"] = cos(g["det"], g["full"]); rows[-1]["cos_det_band"] = cos(g["det"], g["band"])
    rows[-1]["full_top2_share"] = float(g["full"].abs().flatten().topk(2).values.pow(2).sum() / g["full"].pow(2).sum())
a = {m: np.array([r[m] for r in rows]) for m in ("fd_hard", "fd_band", "det", "full", "band")}
res = dict(corr_det_vs_fd_hard=float(np.corrcoef(a["det"], a["fd_hard"])[0, 1]), corr_full_vs_fd_hard=float(np.corrcoef(a["full"], a["fd_hard"])[0, 1]),
           corr_band_vs_fd_band=float(np.corrcoef(a["band"], a["fd_band"])[0, 1]), corr_band_vs_fd_hard=float(np.corrcoef(a["band"], a["fd_hard"])[0, 1]),
           sign_det=float(np.mean(np.sign(a["det"]) == np.sign(a["fd_hard"]))), sign_full=float(np.mean(np.sign(a["full"]) == np.sign(a["fd_hard"]))), sign_band=float(np.mean(np.sign(a["band"]) == np.sign(a["fd_band"]))),
           cos_det_full=float(np.mean([r["cos_det_full"] for r in rows if "cos_det_full" in r])), cos_det_band=float(np.mean([r["cos_det_band"] for r in rows if "cos_det_band" in r])),
           full_top2_share=float(np.mean([r["full_top2_share"] for r in rows if "full_top2_share" in r])), rows=rows)
# value agreement of the band variant with the hard D2 over all 64 baseline + noise40 frames
hv, bv = [], []
for name in ("baseline", "noise40"):
    Pm = W[name].astype(np.float32) / 255
    for y, x, sz in nb:
        f = np.ascontiguousarray(Pm[y:y + sz, x:x + sz]); hv.append(C.d2_hard(ms, f))
        with torch.no_grad(): bv.append(float(C.d2_logit(ms, norm(torch.from_numpy(f).to(C.dev), "band"))))
hv, bv = np.array(hv), np.array(bv); res["band_vs_hard_value"] = dict(pearson=float(np.corrcoef(hv, bv)[0, 1]), mean_abs_diff=float(np.abs(hv - bv).mean()), wins_base_over_noise40=int((bv[:64] > bv[64:]).sum()))
json.dump(res, open(f"{C.OUT}/p1b_gradcheck.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
