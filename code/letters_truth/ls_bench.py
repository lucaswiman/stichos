"""LetterSeg-based frame scores on the project's scorer benchmark (bench.py) and on the 678 text / no-text windows.
  shape : minus the mean cosine similarity of LetterSeg's features at the letter-centre peaks of the frame (diversity of letter shapes)
  peak  : mean centre response at those peaks
  both  : peak minus similarity
Each is computed on the frame as stored (suffix _up) and averaged over the 8 turned / mirrored views (suffix _8), since a scorer must not
depend on orientation. usage: ls_bench.py TAG"""
import sys, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import letterseg as LS, bench
net = LS.load(sys.argv[1]); tag = sys.argv[1]
@torch.no_grad()
def frame_stats(S):
    """S [N,192,192] numpy soft-rank frames -> (similarity [N], peak [N]) for the frames as given"""
    sim, pk = [], []
    for i in range(0, len(S), 64):
        x = torch.from_numpy(np.ascontiguousarray(S[i:i + 64], dtype=np.float32)).cuda()[:, None]; zi, zc, zh = net(x); H = torch.sigmoid(zh)[:, 0]; D = F.avg_pool2d(net.last_d2, 5, 1, 2); M = (H == F.max_pool2d(H[:, None], 5, 1, 2)[:, 0]) & (H > 0.15)
        for b in range(len(x)):
            ys, xs = torch.nonzero(M[b], as_tuple=True); o = torch.argsort(H[b][ys, xs], descending=True)[:16]; ys, xs = ys[o], xs[o]
            if len(ys) < 3: sim.append(1.0); pk.append(float(H[b].max())); continue
            f = F.normalize(D[b][:, ys, xs].t(), dim=1); s = f @ f.t(); n = len(ys); sim.append(float((s.sum() - s.diag().sum()) / (n * (n - 1)))); pk.append(float(H[b][ys, xs].mean()))
    return np.array(sim), np.array(pk)
def views(S):
    for k in range(4):
        v = np.rot90(S, k, (1, 2)); yield v; yield v[:, :, ::-1]
def scores(S4):
    """S4 [maps, frames, 192, 192] -> dict of [maps, frames] score arrays"""
    m, f = S4.shape[:2]; S = S4.reshape(m * f, 192, 192); sim_u, pk_u = frame_stats(S); a = [frame_stats(v) for v in views(S)]; sim8 = np.mean([x[0] for x in a], 0); pk8 = np.mean([x[1] for x in a], 0)
    r = lambda z: z.reshape(m, f); return dict(shape_up=r(-sim_u), peak_up=r(pk_u), both_up=r(pk_u - sim_u), shape_8=r(-sim8), peak_8=r(pk8), both_8=r(pk8 - sim8))
sc = {g: scores(bench.B(g)["S"]) for g in ("s1", "o3")}; W, y = bench.windows(); w = scores(W[None])
for k in sc["s1"]:
    print(f"\n== LetterSeg {k} ({tag}); text / no-text window AUROC {bench.window_auroc(w[k][0]):.3f}"); bench.report(f"letterseg_{tag}_{k}", {g: sc[g][k] for g in sc}, note="LetterSeg-based frame score, no training on real maps")
