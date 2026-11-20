"""Can a model's own map tell which 1 cm frames hold dense writing? (2026-11-19, after trace_quality.py: LetterSeg traces ~9% of every frame
as ink whatever the true density, so tracing is right where writing is dense and wrong where it is sparse.) For the weak model and the
selected label-free update (u2_r1), per frame of every region: the map's mean, its share above 0.5, against the true ink share (standard
map > 0.5); and LetterSeg's tracing precision against the true ink share. usage: density_check.py -> printed table"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F, importlib
R = "/home/lucaswiman/personal/scrollprize"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import dense_lib as DL, letterseg as LSM, pages as PG
FOLD = dict(r1="foldA", r2="foldA", r7="foldA", r3="foldB", r4="foldB", r6="foldB", r5="foldA", r8="foldA", r9="foldA"); nets = {t: LSM.load(t) for t in ("foldA", "foldB")}
SEL = torch.load(f"{R}/outputs/scorer_loss/A2/ls_s0_rd2_foldA/step100.pt", map_location="cpu")
rows = []
for reg in FOLD:
    os.environ["A2_REGION"] = "" if reg == "r1" else reg
    import a2_common; importlib.reload(a2_common); AC = a2_common
    ct, ink, sup, canon, pub = AC.load_data(); v = AC.to_vol(ct); model, tp = AC.load_model(train=False); base = {n: p.detach().clone() for n, p in tp}
    Mw = torch.from_numpy(AC.full_map(model, v).astype(np.float32)).cuda()
    for n, p in tp: p.data.copy_(SEL[n].to(p.device))
    Ms = torch.from_numpy(AC.full_map(model, v).astype(np.float32)).cuda()
    C = torch.from_numpy(DL.canon(reg)).cuda(); ne = torch.from_numpy((np.asarray(ct).max(-1) > 0)).cuda(); net = nets[FOLD[reg]]
    for fy in range(0, 2049, 256):
        for fx in range(0, 2049, 256):
            sl = (slice(fy, fy + 1024), slice(fx, fx + 1024))
            if float(ne[sl].float().mean()) < 0.9: continue
            Ci = (C[sl] > 0.5) & ne[sl]; row = dict(reg=reg, true=float(Ci.float().mean()))
            for tag, M in (("w", Mw), ("s", Ms)):
                P = M[sl]
                with torch.no_grad(): zi, _, _ = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192))
                tr = F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0]; ti = (tr >= 0.6) & ne[sl]
                row.update({f"{tag}_mean": float(P[ne[sl]].mean()), f"{tag}_gt5": float((P[ne[sl]] > 0.5).float().mean()), f"{tag}_prec": float((ti & Ci).sum() / ti.sum().clamp(min=1)), f"{tag}_traced": float(ti.float().mean())})
            rows.append(row)
    del v, model; torch.cuda.empty_cache(); print(reg, "frames", sum(r["reg"] == reg for r in rows), flush=True)
json.dump(rows, open(f"{R}/outputs/scorer_loss/density_check.json", "w"))
t = np.array([r["true"] for r in rows])
for tag, name in (("w", "weak model"), ("s", "selected update")):
    m = np.array([r[f"{tag}_mean"] for r in rows]); g = np.array([r[f"{tag}_gt5"] for r in rows]); pr = np.array([r[f"{tag}_prec"] for r in rows]); tr = np.array([r[f"{tag}_traced"] for r in rows])
    print(f"{name}: correlation with true ink share over {len(rows)} frames: map mean {np.corrcoef(m, t)[0,1]:+.2f}, share > 0.5 {np.corrcoef(g, t)[0,1]:+.2f} | traced share {tr.mean():.3f} (corr with true {np.corrcoef(tr, t)[0,1]:+.2f}) | tracing precision {pr.mean():.2f}, corr with true ink share {np.corrcoef(pr, t)[0,1]:+.2f}")
    q = np.quantile(g, [0.5]); hi = g >= q[0]
    print(f"   frames in the top half by the map's own share > 0.5: true ink share {t[hi].mean():.3f} vs {t[~hi].mean():.3f}; tracing precision {pr[hi].mean():.2f} vs {pr[~hi].mean():.2f}")
    for lo, hi_ in ((0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 1)):
        k = (t >= lo) & (t < hi_); print(f"   true ink share {lo:.2f}-{hi_:.2f}: {k.sum():3d} frames, tracing precision {pr[k].mean():.2f}")
