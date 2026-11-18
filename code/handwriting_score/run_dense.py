"""Dense tier-2-lite heatmap: B1/B2 + z_min on a quarter-frame-stride grid over the whole Scroll-1 segment (K=10; N3a,N5a for B1; N4,N5a for B2)."""
import sys, os, time, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from frames import *
K = 10
aw, vw, S0 = load_working(); side = side_px(); st = side // 4
POS = [(y, x) for y in range(0, aw.shape[0] - side + 1, st) for x in range(0, aw.shape[1] - side + 1, st) if vw[y:y+side, x:x+side].mean() >= 0.8]
def sig(Pf, M):
    Bs, S = rank_maps(Pf, M); return B1(Bs, M)[0], B2(Bs, M)["B2"]
def work(p):
    y, x = p; M = vw[y:y+side, x:x+side]; Pf = aw[y:y+side, x:x+side] * M
    rng = np.random.default_rng(y * 10007 + x)
    r = sig(Pf, M); nl = {n: np.array([sig(NULLS[n](Pf, M, rng), M) for _ in range(K)]) for n in NULLS}
    return dict(y=y, x=x, real=r, nulls=nl, ink=float(((Pf > .5) & M).sum() / M.sum()))
if __name__ == "__main__":
    t = time.time()
    with Pool(16) as pl: res = pl.map(work, POS, chunksize=2)
    pickle.dump(dict(res=res, side=side, st=st, shape=aw.shape), open("/home/lucaswiman/personal/scrollprize/outputs/handwriting_score/dense.pkl", "wb"))
    print(len(res), time.time() - t)
