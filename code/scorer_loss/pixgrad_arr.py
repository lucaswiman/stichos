"""Pixel-space check of candidate handwriting objectives (after outputs/fable_suggestions/pixgrad.py, Opus agent, 2026-11-19).
For 1 cm frames of the weak map: the cosine between the direction an objective asks the MAP to move in (no ink model involved) and the
direction that would raise the map's agreement with the standard map. A random direction gives about +-0.005.
Objectives: ctr = LetterSeg centre strength + 0.3 x naming entropy (the gradient route as run); arr = arrangement contrast (centre strength as is
minus with 128 px tiles shuffled, 4 shuffles); trace = squared distance to LetterSeg's own traced ink of the frame (the tracing route, as a gradient).
usage: pixgrad_arr.py"""
import sys, numpy as np, torch, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/letters_truth", "code/scorer_loss", "code/scoring_eval/hw", "code/scoring_eval/hw/idea4"): sys.path.insert(0, f"{R}/{p}")
import letterseg as LSM, pages as PG, dense_lib as DL
dev = "cuda"; corr = lambda a, b: ((a - a.mean()) * (b - b.mean())).sum() / ((a - a.mean()).norm() * (b - b.mean()).norm() + 1e-8); pool = lambda x: torch.from_numpy(cv2.resize(np.asarray(x, np.float32), (192, 192), interpolation=cv2.INTER_AREA)).to(dev)
def outs(net, P): zi, zc, zh = net(PG.soft_rank(P.view(1, 1, 192, 192)).view(1, 1, 192, 192)); return zi.float(), zc.float(), torch.sigmoid(zh.float())[0, 0]
def ctr_only(net, P): return outs(net, P)[2].flatten().topk(40).values.mean()
def l_ctr(net, P, g):
    zi, zc, h = outs(net, P); pc = F.softmax(zc, 1)[0]; ln_ = 1 - pc[24]; q = pc[:24] / ln_.clamp(min=1e-4); ent = (-(q * torch.log(q + 1e-6)).sum(0) * ln_.detach()).sum() / ln_.detach().sum().clamp(min=1e-4); return -h.flatten().topk(40).values.mean() + 0.3 * ent
def shuf(P, g): B = P.view(8, 24, 8, 24).permute(0, 2, 1, 3).reshape(64, 24, 24); return B[torch.randperm(64, generator=g, device=dev)].view(8, 8, 24, 24).permute(0, 2, 1, 3).reshape(192, 192)
def l_arr(net, P, g): return torch.stack([ctr_only(net, shuf(P, g)) for _ in range(4)]).mean() - ctr_only(net, P)
def l_trace(net, P, g):
    with torch.no_grad(): t = torch.sigmoid(outs(net, P)[0])[0, 0]
    return ((P - t) ** 2).mean()
for tag, regs in (("foldA", ("r1", "r2", "r7")), ("foldB", ("r3", "r4", "r6"))):
    net = LSM.load(tag); [p.requires_grad_(False) for p in net.parameters()]
    for r in regs:
        ct = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); C = DL.canon(r); P0 = np.load(f"{R}/outputs/scorer_loss/wtl/P0_{r}.npy").astype(np.float32); ne = np.asarray(ct[::16, ::16]).max(-1) > 0; rows = {k: [] for k in ("ctr", "arr", "trace")}
        for y in range(0, 2049, 512):
            for x in range(0, 2049, 512):
                if ne[y // 16:(y + 1024) // 16, x // 16:(x + 1024) // 16].mean() < 0.98: continue
                T = pool(C[y:y + 1024, x:x + 1024])
                if T.std() < 0.05: continue
                Pt = pool(P0[y:y + 1024, x:x + 1024]).requires_grad_(True); gc, = torch.autograd.grad(corr(Pt, T), Pt)
                for k, fn in (("ctr", l_ctr), ("arr", l_arr), ("trace", l_trace)):
                    g = torch.Generator(device=dev); g.manual_seed(0); P = pool(P0[y:y + 1024, x:x + 1024]).requires_grad_(True); gr, = torch.autograd.grad(fn(net, P, g), P); d = -gr; rows[k].append(float((d * gc).sum() / (d.norm() * gc.norm() + 1e-12)))
        print(f"{r} ({tag}, {len(rows['ctr'])} frames): cosine with the truth direction | " + " | ".join(f"{k} {np.mean(v):+.3f} (frames > 0: {int((np.array(v) > 0).sum())}/{len(v)})" for k, v in rows.items()), flush=True)
