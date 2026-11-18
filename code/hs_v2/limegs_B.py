"""B1 (2 cm context frame) and B2 (1 cm native + 2 cm context) on every LimeGS window, with same-frame nulls
N3a, N4, N5a (K=10 each), using handwriting_score/hs_core.py unchanged (imported read-only)."""
import sys, time, pickle, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/handwriting_score")
from multiprocessing import Pool
from hs_core import rank_maps, B1, B2, NULLS
R = "/home/lucaswiman/personal/scrollprize"
K = 10
D = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz")
Pn, Mn, Pc, Mc = D["Pn"], D["Mn"], D["Pc"], D["Mc"]

def sig(Pf, M, do_b1):
    Bs, S = rank_maps(Pf, M)
    out = B2(Bs, M)
    if do_b1:
        b1, phi, tau = B1(Bs, M); out.update(B1=b1, phi=phi, tau=tau)
    return out

def work(i):
    t0 = time.time(); res = dict(i=i)
    for tag, Pf, M, b1 in (("n", Pn[i].astype(np.float32), Mn[i], False), ("c", Pc[i].astype(np.float32), Mc[i], True)):
        if M.mean() < 0.3: res[tag] = None; continue
        rng = np.random.default_rng(1000 + i)
        r = dict(real=sig(Pf, M, b1), nulls={}, valid=float(M.mean()),
                 ink_frac=float(((Pf > 0.5) & M).sum() / M.sum()), meanP=float(Pf[M].mean()))
        for n, fn in NULLS.items():
            r["nulls"][n] = [sig(fn(Pf, M, rng), M, b1) for _ in range(K)]
        res[tag] = r
    res["t"] = time.time() - t0
    return res

if __name__ == "__main__":
    t = time.time()
    with Pool(16) as p:
        out = []
        for k, r in enumerate(p.imap(work, range(len(Pn)), chunksize=1)):
            out.append(r)
            if k % 50 == 0: print(k, round(time.time() - t), flush=True)
    pickle.dump(out, open(f"{R}/outputs/hs_v2/limegs_B.pkl", "wb"))
    print("done", len(out), time.time() - t)
