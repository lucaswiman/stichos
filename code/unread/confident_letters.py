"""Are the letter model's most confident detections accurate enough to learn from on a weak map? (2026-11-20) For 1 cm frames of the weak
model's map: letter centres = local maxima of LetterSeg's centre response; traced ink (>= 0.6) within 1.2 mm of a centre whose response is
>= T counts as 'confident'. Precision against the reference (PHerc139: published full-resolution prediction; Scroll 1: standard model) and
the share of the frame area labelled, for several T. usage: confident_letters.py"""
import sys, os, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw"); sys.path.insert(0, f"{R}/code/scorer_loss")
import letterseg as LSM, pages as PG, dense_lib as DL
nets = {t: LSM.load(t) for t in ("foldA", "foldB")}; TS = (0.0, 0.3, 0.5, 0.7, 0.85)
yy, xx = torch.meshgrid(torch.arange(1024, device="cuda"), torch.arange(1024, device="cuda"), indexing="ij")
@torch.no_grad()
def frame(net, P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); tr = F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0]
    h = torch.sigmoid(zh.float())[0, 0]; pk = (h == F.max_pool2d(h[None, None], 5, 1, 2)[0, 0]) & (h > 0.1); ys, xs = torch.nonzero(pk, as_tuple=True); sc = 1024 / h.shape[0]
    best = torch.zeros(1024, 1024, device="cuda")   # for every pixel: the strongest centre within 1.2 mm (125 px)
    for y, x, v in zip(ys.tolist(), xs.tolist(), h[ys, xs].tolist()):
        cy, cx = (y + .5) * sc, (x + .5) * sc; y0, y1, x0, x1 = int(max(0, cy - 125)), int(min(1024, cy + 125)), int(max(0, cx - 125)), int(min(1024, cx + 125))
        m = ((yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2) <= 125 ** 2; best[y0:y1, x0:x1] = torch.where(m, torch.clamp(best[y0:y1, x0:x1], min=v), best[y0:y1, x0:x1])
    return tr, best, len(ys)
def measure(name, M, C, ne, net, x_hi):
    st = {t: [0, 0, 0] for t in TS}; nfr = 0; ncen = 0
    for fy in range(0, 2049, 256):
        for fx in range(0, x_hi, 256):
            sl = (slice(fy, fy + 1024), slice(fx, fx + 1024))
            if float(ne[sl].float().mean()) < 0.9: continue
            tr, best, k = frame(net, M[sl]); nfr += 1; ncen += k
            for t in TS:
                m = (tr >= 0.6) & (best >= t) & ne[sl]; st[t][0] += int((m & C[sl]).sum()); st[t][1] += int(m.sum()); st[t][2] += int(ne[sl].sum())
    print(f"{name:26s} ({nfr} frames, {ncen / max(nfr, 1):.0f} centres per frame): " + " | ".join(f"T>={t}: real {v[0] / max(v[1], 1):.2f}, area {v[1] / max(v[2], 1):.3f}" for t, v in st.items()), flush=True)
for sec, fold in (("a1", "foldA"), ("a2", "foldA"), ("a3", "foldA"), ("a4", "foldA")):
    M = torch.from_numpy(np.load(f"{R}/outputs/scorer_loss/wtl/P0_{sec}.npy").astype(np.float32)).cuda(); C = torch.from_numpy(np.load(f"{R}/outputs/scorer_loss/pilot_{sec}/ref.npy").astype(np.float32)).cuda() > 0.5
    measure(f"PHerc139 {sec} weak map", M, C, M != 0, nets[fold], 513)
for reg, fold in (("r1", "foldA"), ("r2", "foldA"), ("r3", "foldB"), ("r6", "foldB")):
    M = torch.from_numpy(np.load(f"{R}/outputs/scorer_loss/wtl/P0_{reg}.npy").astype(np.float32)).cuda(); C = torch.from_numpy(DL.canon(reg)).cuda() > 0.5; ne = torch.from_numpy(np.load(f"{DL.pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r")[:, :, 8] > 0).cuda()
    measure(f"Scroll 1 {reg} weak map", M, C, ne, nets[fold], 513)
