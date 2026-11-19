"""Label-free ratings of an ink map from LetterSeg, compared with agreement with the standard map. usage: ls_rate.py TAG r1 r2 ...
Per map: shape similarity (mean cosine similarity of LetterSeg's features at up to 16 letter-centre peaks per frame; lower = more varied
letter shapes), peak strength (mean centre response at those peaks). Maps: weak, after 3 / 10 simulated letters, after the whole half,
after region 1's 3 letters, loop rounds, collapsed gradient maps where present. Prints per region the Spearman correlation with agreement."""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
from scipy.stats import spearmanr
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import letterseg as LS, dense_lib as DL, pages
net = LS.load(sys.argv[1])
@torch.no_grad()
def stats(P):
    Pt = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).cuda(); out = []
    for y in range(0, 2049, 256):
        for x in range(0, 2049, 256):
            zi, zc, zh = net(pages.soft_rank(F.interpolate(Pt[y:y + 1024, x:x + 1024][None, None], size=192, mode="area")).view(1, 1, 192, 192)); h = torch.sigmoid(zh)[0, 0]; d2 = net.last_d2[0]
            pk = (h == F.max_pool2d(h[None, None], 5, 1, 2)[0, 0]) & (h > 0.15); ys, xs = torch.nonzero(pk, as_tuple=True); o = torch.argsort(h[ys, xs], descending=True)[:16]; ys, xs = ys[o], xs[o]
            if len(ys) < 3: continue
            f = F.normalize(F.avg_pool2d(d2[None], 5, 1, 2)[0][:, ys, xs].t(), dim=1); sim = f @ f.t(); n = len(ys); out.append((float((sim.sum() - sim.diag().sum()) / (n * (n - 1))), float(h[ys, xs].mean())))
    a = np.array(out); return float(a[:, 0].mean()), float(a[:, 1].mean())
res = {}
for r in sys.argv[2:]:
    ref = DL.Ref(r); M = {"weak": f"{R}/outputs/scorer_loss/wtl/P0_{r}.npy"}
    for k in ("own3", "own10", "ownhalf", "letters3_r1", "loop1_foldA", "loop2_foldA", "loop3_foldA", "lsgrad", "lsgraddiv", "loop1_foldA2"):
        f = f"{R}/outputs/scorer_loss/maps/{r}_{k}.npy"
        if os.path.exists(f): M[k] = f
    rows = []
    for k, f in M.items(): P = np.load(f).astype(np.float32); s, pkk = stats(P); a = ref(P); rows.append((k, a["all"], s, pkk)); print(f"{r} {k:14s} agreement {a['all']:.3f}  shape similarity {s:.3f}  peak strength {pkk:.3f}", flush=True)
    s_std, p_std = stats(DL.canon(r)); print(f"{r} standard map: shape similarity {s_std:.3f}, peak strength {p_std:.3f}")
    ag = [x[1] for x in rows]; print(f"{r}: Spearman with agreement over {len(rows)} maps: shape similarity {spearmanr(ag, [-x[2] for x in rows]).correlation:+.2f} (sign flipped), peak strength {spearmanr(ag, [x[3] for x in rows]).correlation:+.2f}"); res[r] = rows
json.dump(res, open(f"{R}/outputs/letterseg/ls_rate_{sys.argv[1]}.json", "w"), indent=1)
