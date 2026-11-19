"""CPU-only: does a label-free per-frame trust score pick frames where LetterSeg's traces on the weak map are mostly real ink?"""
import os, sys; os.environ["CUDA_VISIBLE_DEVICES"] = ""
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/letters_truth", "code/scorer_loss", "code/scoring_eval/hw", "code/scoring_eval/hw/idea4"): sys.path.insert(0, f"{R}/{p}")
import numpy as np, torch, torch.nn.functional as F, cv2
torch.set_num_threads(4)
import letterseg as LSM, pages as PG, dense_lib as DL
from scipy.stats import spearmanr
def net_for(tag):
    m = LSM.LetterSeg(load=False); m.load_state_dict(torch.load(f"{R}/outputs/letterseg/{tag}.pt", map_location="cpu")); return m.eval()
pool = lambda x: torch.from_numpy(cv2.resize(np.asarray(x, np.float32), (192, 192), interpolation=cv2.INTER_AREA))
@torch.no_grad()
def read(net, P):   # P [192,192] -> ink prob [192,192], centre strength (top16 peaks), shape similarity, orientation specificity
    X = PG.soft_rank(P.view(1, 1, 192, 192)).view(1, 1, 192, 192); outs = []
    for k in range(4):
        for fl in (False, True):
            v = torch.rot90(X, k, (2, 3)); v = v.flip(3) if fl else v; zi, zc, zh = net(v); h = torch.sigmoid(zh)[0, 0]
            outs.append((zi, h, net.last_d2))
    zi, h, d2 = outs[0]; ink = torch.sigmoid(zi)[0, 0]
    pk = (h == F.max_pool2d(h[None, None], 5, 1, 2)[0, 0]) & (h > 0.15); ys, xs = torch.nonzero(pk, as_tuple=True); o = torch.argsort(h[ys, xs], descending=True)[:16]
    ctr = float(h[ys[o], xs[o]].mean()) if len(o) else 0.0; sim = 1.0
    if len(o) >= 3: f = F.normalize(F.avg_pool2d(d2, 5, 1, 2)[0][:, ys[o], xs[o]].t(), dim=1); sm = f @ f.t(); sim = float((sm.sum() - sm.diag().sum()) / (len(o) * (len(o) - 1)))
    c_all = [float(hh.flatten().topk(16).values.mean()) for _, hh, _ in outs]; spec = c_all[0] - np.mean(c_all[1:])
    return ink, ctr, sim, spec
rows = []
for tag, regs in (("foldA", ("r1", "r2", "r7")), ("foldB", ("r3", "r4", "r6"))):
    net = net_for(tag)
    for r in regs:
        ct = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ct[::16, ::16]).max(-1) > 0; C = DL.canon(r); P0 = np.load(f"{R}/outputs/scorer_loss/wtl/P0_{r}.npy").astype(np.float32)
        for y in range(0, 2049, 256):
            for x in range(0, 2049, 256):
                if ne[y // 16:(y + 1024) // 16, x // 16:(x + 1024) // 16].mean() < 0.98: continue
                ink, ctr, sim, spec = read(net, pool(P0[y:y + 1024, x:x + 1024])); T = pool(C[y:y + 1024, x:x + 1024]) > 0.5
                tr = ink >= 0.6; n = int(tr.sum()); real = int((tr & T).sum())
                rows.append((r, y, x, ctr, sim, spec, n, real, float(T.float().mean())))
        print(r, "done", flush=True)
import json; json.dump(rows, open(f"{R}/outputs/fable_suggestions/trust_rows.json", "w"))
a = np.array([x[3:] for x in rows], float); regs = np.array([x[0] for x in rows])
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
prec = a[:, 4] / np.maximum(a[:, 3], 1); ok = a[:, 3] >= 50
out = [f"{len(rows)} frames (1 cm, stride 2.5 mm, six regions, LetterSeg fold not trained on the region's noise); frames with >= 50 traced px: {ok.sum()}",
       f"pooled trace precision, all frames: {a[ok,4].sum()/a[ok,3].sum():.3f}"]
for name, T in (("centre strength", z(a[:, 0])), ("- shape similarity", -z(a[:, 1])), ("orientation specificity", z(a[:, 2])), ("trust = c - s + o", z(a[:, 0]) - z(a[:, 1]) + z(a[:, 2])), ("c - s", z(a[:, 0]) - z(a[:, 1]))):
    t = T[ok]; p = prec[ok]; sr = spearmanr(t, p)[0]; idx = np.argsort(-t)
    msg = f"{name}: Spearman with per-frame precision {sr:+.2f}; pooled precision of top 15 / 30 / 60 frames: " + " / ".join(f"{a[ok][idx[:k],4].sum()/a[ok][idx[:k],3].sum():.3f}" for k in (15, 30, 60))
    msg += " | regions of top 30: " + ",".join(f"{rr}:{int((regs[ok][idx[:30]]==rr).sum())}" for rr in ("r1","r2","r3","r4","r6","r7"))
    out.append(msg)
for rr in ("r1","r2","r3","r4","r6","r7"):
    m = ok & (regs == rr); out.append(f"  {rr}: frames {m.sum()}, pooled precision {a[m,4].sum()/max(a[m,3].sum(),1):.3f}")
print("\n".join(out)); open(f"{R}/outputs/fable_suggestions/trust_cpu.txt", "w").write("\n".join(out) + "\n")
