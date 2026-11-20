"""Why does region 1's tracing work and the other regions' not? (2026-11-19) For each Scroll 1 region, on the weak model's map of the left
half (where tracing trains): LetterSeg's traced labels (ink >= 0.6, background <= 0.1) on a grid of 1 cm frames, compared with the truth
(standard model's map > 0.5 = ink, < 0.2 = background; and the region's hand labels). Next to label-free statistics of the same frames
that could be computed on an unread scroll: arrangement contrast, LetterSeg centre strength, share of the frame traced as ink.
usage: trace_quality.py   -> outputs/scorer_loss/trace_quality.json and a printed table"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import importlib, dense_lib as DL
import letterseg as LSM, pages as PG
FOLD = dict(r1="foldA", r2="foldA", r7="foldA", r3="foldB", r4="foldB", r6="foldB", r5="foldA", r8="foldA", r9="foldA")
nets = {t: LSM.load(t) for t in ("foldA", "foldB")}
def shuf(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=g, device=P.device)]
    return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def ls(net, P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192))
    return float(torch.sigmoid(zh.float())[0, 0].flatten().topk(40).values.mean()), F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0]
res = {}
for reg in ["r1", "r2", "r7", "r3", "r4", "r6", "r5", "r8", "r9"]:
    os.environ["A2_REGION"] = "" if reg == "r1" else reg
    import a2_common; importlib.reload(a2_common); AC = a2_common
    ct, ink, sup, canon, pub = AC.load_data(); v = AC.to_vol(ct); model, tp = AC.load_model(train=False); M = torch.from_numpy(AC.full_map(model, v).astype(np.float32)).cuda()
    C = torch.from_numpy(DL.canon(reg)).cuda(); ne = torch.from_numpy((np.asarray(ct).max(-1) > 0)).cuda(); I = torch.from_numpy(np.asarray(ink)).cuda(); Su = torch.from_numpy(np.asarray(sup)).cuda()
    net = nets[FOLD[reg]]; g = torch.Generator(device="cuda"); g.manual_seed(0); rows = []
    for fy in range(0, 2049, 256):
        for fx in range(0, 1536 - 1023, 256):
            sl = (slice(fy, fy + 1024), slice(fx, fx + 1024)); P = M[sl]
            if float(ne[sl].float().mean()) < 0.9: continue
            c0, tr = ls(net, P); c1, _ = ls(net, shuf(P, g)); ti = (tr >= 0.6) & ne[sl]; tb = (tr <= 0.1) & ne[sl]; Ci = C[sl] > 0.5; Cb = C[sl] < 0.2
            hi = ti & Su[sl]; hb = tb & Su[sl]
            rows.append(dict(contrast=c0 - c1, ctr=c0, ink_share=float(ti.float().mean()), prec_ink=float((ti & Ci).sum() / ti.sum().clamp(min=1)), prec_bg=float((tb & Cb).sum() / tb.sum().clamp(min=1)),
                             recall=float((ti & Ci).sum() / (Ci & ne[sl]).sum().clamp(min=1)), hand_prec=float((hi & I[sl]).sum() / hi.sum().clamp(min=1)) if int(hi.sum()) > 200 else None,
                             hand_bg=float((hb & ~I[sl]).sum() / hb.sum().clamp(min=1)) if int(hb.sum()) > 200 else None, true_ink=float((Ci & ne[sl]).float().mean())))
    agg = {k: float(np.nanmean([np.nan if r[k] is None else r[k] for r in rows])) for k in rows[0]}; agg["frames"] = len(rows); res[reg] = agg
    print(f"{reg}: frames {len(rows):2d} | traced ink that is real (vs standard map) {agg['prec_ink']:.2f}, traced background that is real {agg['prec_bg']:.2f}, real ink traced {agg['recall']:.2f}"
          f" | vs hand labels: ink {agg['hand_prec']:.2f}, background {agg['hand_bg']:.2f} | label-free: contrast {agg['contrast']:+.3f}, centre {agg['ctr']:.3f}, traced share {agg['ink_share']:.3f}, true ink share {agg['true_ink']:.3f}", flush=True)
    del v, model; torch.cuda.empty_cache()
json.dump(res, open(f"{R}/outputs/scorer_loss/trace_quality.json", "w"), indent=1)
