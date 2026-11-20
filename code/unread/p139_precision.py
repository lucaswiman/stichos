"""Does a letter model trained on THIS scroll's weak-map noise trace it more accurately? PHerc139 sections, weak model's map, left halves;
traced ink (>= 0.6) that is real ink (published full-resolution prediction > 0.5), for the Scroll 1-noise models (foldA, foldB) and the
PHerc139-noise models cross-fitted (p139A: noise a3 a4, used on a1 a2; p139B: noise a1 a2, used on a3 a4). usage: p139_precision.py"""
import sys, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import letterseg as LSM, pages as PG
nets = {t: LSM.load(t) for t in ("foldA", "foldB", "p139A", "p139B")}; OWN = dict(a1="p139A", a2="p139A", a3="p139B", a4="p139B")
@torch.no_grad()
def run(net, P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0], float(torch.sigmoid(zh.float())[0, 0].flatten().topk(40).values.mean())
tot = {}
for sec in ("a1", "a2", "a3", "a4"):
    M = torch.from_numpy(np.load(f"{R}/outputs/scorer_loss/wtl/P0_{sec}.npy").astype(np.float32)).cuda(); C = torch.from_numpy(np.load(f"{R}/outputs/scorer_loss/pilot_{sec}/ref.npy").astype(np.float32)).cuda() > 0.5; ne = M != 0; line = []
    for t in ("foldA", "foldB", OWN[sec]):
        a = b = c = d = 0
        for fy in range(0, 2049, 256):
            for fx in range(0, 513, 256):
                sl = (slice(fy, fy + 1024), slice(fx, fx + 1024))
                if float(ne[sl].float().mean()) < 0.9: continue
                ti = (run(nets[t], M[sl])[0] >= 0.6) & ne[sl]; a += int((ti & C[sl]).sum()); b += int(ti.sum()); c += int((C[sl] & ne[sl]).sum()); d += int(ne[sl].sum())
        line.append(f"{t} {a / max(b, 1):.2f} (traces {b / d:.3f} of the area, finds {a / max(c, 1):.2f} of the real ink)"); k = "own" if t.startswith("p139") else t; tot.setdefault(k, [0, 0]); tot[k][0] += a; tot[k][1] += b
    print(f"{sec}: true ink share {c / d:.3f} | traced ink that is real: " + " | ".join(line), flush=True)
print("all four sections:", ", ".join(f"{k} {v[0] / max(v[1], 1):.3f}" for k, v in tot.items()))
