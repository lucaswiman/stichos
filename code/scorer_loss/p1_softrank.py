"""Pilot 1: does a differentiable soft-rank D2 match the hard-rank D2 (e3_d2.py path) on the E3 frames; is its gradient right?"""
import sys, json, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import p_common as C
from e3_score import boxes
ms = C.load_d2(); W = np.load(f"{C.R}/outputs/scoring_eval/E3/work_maps.npz"); cb, nb = boxes(); res = {}
hard, soft = {}, {}
for name in ("baseline", "noise20", "noise40", "zshift12"):
    P = W[name].astype(np.float32) / 255; h, s = [], []
    for y, x, sz in nb:
        f = np.ascontiguousarray(P[y:y + sz, x:x + sz]); h.append(C.d2_hard(ms, f))
        with torch.no_grad(): s.append(float(C.d2_logit(ms, C.soft_norm(torch.from_numpy(f).to(C.dev)))))
    hard[name] = np.array(h); soft[name] = np.array(s)
    res[name] = dict(mean_hard=float(np.mean(h)), mean_soft=float(np.mean(s)), max_abs_diff=float(np.abs(hard[name] - soft[name]).max()),
                     pearson=float(np.corrcoef(h, s)[0, 1]))
for lvl in ("noise20", "noise40", "zshift12"):
    dh = hard["baseline"] - hard[lvl]; ds = soft["baseline"] - soft[lvl]
    res[f"wins_base_over_{lvl}"] = dict(hard=int((dh > 0).sum()), soft=int((ds > 0).sum()), sign_agree=float(np.mean(np.sign(dh) == np.sign(ds))))
# gradient check: directional derivative vs finite difference on 8 frames, random smooth direction
rng = np.random.default_rng(0); P = W["baseline"].astype(np.float32) / 255; gc = []
import cv2
for k in rng.choice(64, 8, replace=False):
    y, x, sz = nb[k]; f = torch.from_numpy(np.ascontiguousarray(P[y:y + sz, x:x + sz])).to(C.dev).requires_grad_(True)
    l = C.d2_logit(ms, C.soft_norm(f, leak=0.0)); g, = torch.autograd.grad(l, f)
    d = torch.from_numpy(cv2.GaussianBlur(rng.standard_normal((sz, sz)).astype(np.float32), (0, 0), 2)).to(C.dev); d = d / d.abs().max()
    ana = float((g * d).sum()); eps = 2e-3
    with torch.no_grad():
        fd = float(C.d2_logit(ms, C.soft_norm(f + eps * d)) - C.d2_logit(ms, C.soft_norm(f - eps * d))) / (2 * eps)
        # same finite difference through the HARD path (thresholds move with the perturbation)
        fdh = (C.d2_hard(ms, (f + eps * d).cpu().numpy()) - C.d2_hard(ms, (f - eps * d).cpu().numpy())) / (2 * eps)
    gc.append(dict(frame=int(k), analytic_detached_thr=ana, fd_soft=fd, fd_hard=fdh, grad_nonzero_frac=float((g != 0).float().mean())))
res["grad_check"] = gc
a = np.array([[g["analytic_detached_thr"], g["fd_soft"], g["fd_hard"]] for g in gc])
res["grad_corr_analytic_vs_fd_soft"] = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]); res["grad_corr_analytic_vs_fd_hard"] = float(np.corrcoef(a[:, 0], a[:, 2])[0, 1])
json.dump(res, open(f"{C.OUT}/p1_softrank.json", "w"), indent=1); print(json.dumps(res, indent=1))
