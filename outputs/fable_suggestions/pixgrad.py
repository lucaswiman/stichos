"""CPU-only: is LetterSeg's pixel-space gradient on the weak map pointing toward the standard map, or toward the CT weave?"""
import os, sys; os.environ["CUDA_VISIBLE_DEVICES"] = ""
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/letters_truth", "code/scorer_loss", "code/scoring_eval/hw", "code/scoring_eval/hw/idea4"): sys.path.insert(0, f"{R}/{p}")
import numpy as np, torch, torch.nn.functional as F, cv2
torch.set_num_threads(16)
import letterseg as LSM, pages as PG, dense_lib as DL, weave_copy as WC
def net_for(tag):
    m = LSM.LetterSeg(load=False); m.load_state_dict(torch.load(f"{R}/outputs/letterseg/{tag}.pt", map_location="cpu")); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
def hw_loss(net, P):
    zi, zc, zh = net(PG.soft_rank(P.view(1, 1, 192, 192)).view(1, 1, 192, 192)); pc = F.softmax(zc.float(), 1)[0]; ln_ = 1 - pc[24]; q = pc[:24] / ln_.clamp(min=1e-4)
    h_ = torch.sigmoid(zh.float())[0, 0]; ctr = h_.flatten().topk(40).values.mean(); ent = (-(q * torch.log(q + 1e-6)).sum(0) * ln_.detach()).sum() / ln_.detach().sum().clamp(min=1e-4)
    return -ctr + 0.3 * ent
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return (a * b).sum() / (a.norm() * b.norm() + 1e-8)
pool = lambda x: torch.from_numpy(cv2.resize(np.asarray(x, np.float32), (192, 192), interpolation=cv2.INTER_AREA))
out = []
for tag, regs in (("foldA", ("r1", "r2", "r7")), ("foldB", ("r3", "r4", "r6"))):
    net = net_for(tag)
    for r in regs:
        ct = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); W = WC.weave_images(ct, sub=1); C = DL.canon(r); P0 = np.load(f"{R}/outputs/scorer_loss/wtl/P0_{r}.npy").astype(np.float32)
        ne = np.asarray(ct[::16, ::16]).max(-1) > 0
        rows = []
        for y in range(0, 2049, 512):
            for x in range(0, 2049, 512):
                if ne[y // 16:(y + 1024) // 16, x // 16:(x + 1024) // 16].mean() < 0.98: continue
                T = pool(C[y:y + 1024, x:x + 1024]); Wk = torch.stack([pool(W[k, y:y + 1024, x:x + 1024]) for k in range(12)])
                if T.std() < 0.05: continue
                P = pool(P0[y:y + 1024, x:x + 1024]).clone().requires_grad_(True)
                S0 = PG.soft_rank(P.detach().view(1, 1, 192, 192)).view(192, 192)
                tink = T > 0.5; reach = float(((S0 > 0) & tink).sum() / tink.sum().clamp(min=1))      # true ink inside the weak map's top 28% (the only pixels that get gradient)
                L = hw_loss(net, P); g, = torch.autograd.grad(L, P); d = -g
                Pt = P.detach().clone().requires_grad_(True); gc, = torch.autograd.grad(corr(Pt, T), Pt)
                cos_truth = float(corr(d.flatten(), gc.flatten()) if False else (d * gc).sum() / (d.norm() * gc.norm() + 1e-12))
                nzf = float((g.abs() > 0).float().mean())
                # pixel-space descent: 40 normalised steps, rms step 0.004, mean ink held
                Pd = P.detach().clone(); m0 = Pd.mean(); c0 = float(corr(Pd, T)); w0 = float(max(abs(corr(Pd, Wk[k])) for k in range(12))); L0 = float(L)
                Pr = Pd.clone(); gen = torch.Generator().manual_seed(0)
                for it in range(40):
                    Pd.requires_grad_(True); Lk = hw_loss(net, Pd); gk, = torch.autograd.grad(Lk, Pd)
                    with torch.no_grad(): Pd = (Pd - 0.004 * gk / (gk.pow(2).mean().sqrt() + 1e-12)); Pd = (Pd - Pd.mean() + m0).clamp(0, 1)
                    with torch.no_grad(): n_ = torch.randn(192, 192, generator=gen); n_ = torch.from_numpy(cv2.GaussianBlur(n_.numpy(), (0, 0), 2)); Pr = (Pr + 0.004 * n_ / n_.pow(2).mean().sqrt()); Pr = (Pr - Pr.mean() + m0).clamp(0, 1)
                L1 = float(hw_loss(net, Pd)); c1 = float(corr(Pd, T)); w1 = float(max(abs(corr(Pd, Wk[k])) for k in range(12))); cr = float(corr(Pr, T))
                rows.append((cos_truth, nzf, reach, L0, L1, c0, c1, cr, w0, w1))
        a = np.array(rows); msg = (f"{r} ({tag}, {len(a)} frames): ink share of standard map>0.5 in frames {float(np.mean([0])):.0f} | grad nonzero frac {a[:,1].mean():.2f} | true ink inside weak top-28% {a[:,2].mean():.2f} | "
              f"cos(descent, d agreement) mean {a[:,0].mean():+.3f} (frames >0: {(a[:,0]>0).sum()}/{len(a)}) | pixel descent 40 steps: loss {a[:,3].mean():+.3f}->{a[:,4].mean():+.3f}, "
              f"agreement {a[:,5].mean():.3f}->{a[:,6].mean():.3f} (random smooth steps {a[:,7].mean():.3f}), weave max|corr| {a[:,8].mean():.3f}->{a[:,9].mean():.3f}")
        print(msg, flush=True); out.append(msg)
open(f"{R}/outputs/fable_suggestions/pixgrad_cpu.txt", "w").write("\n".join(out) + "\n")
