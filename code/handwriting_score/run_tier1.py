"""B1/B2 on real frames + nulls N3a,N4,N5a (K draws) + calibration (null draw run as a frame)."""
import sys, os, time, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from frames import *
K = 10
aw, vw, S0 = load_working(); FR = cut_frames(aw, vw, S0)

def sig(Pf, M):
    Bs, S = rank_maps(Pf, M)
    b1, phi, tau = B1(Bs, M); b2 = B2(Bs, M)
    return dict(B1=b1, phi=phi, tau=tau, **b2)

def work(f):
    t0 = time.time()
    y, x, sd = f["y"], f["x"], f["side"]
    Pf = aw[y:y+sd, x:x+sd].copy(); M = vw[y:y+sd, x:x+sd]
    Pf = Pf * M
    rng = np.random.default_rng(1000 + f["id"])
    out = dict(frame=f, real=sig(Pf, M), nulls={}, calib={})
    out["cov"] = dict(ink_frac=float(((Pf > 0.5) & M).sum() / M.sum()), meanP=float(Pf[M].mean()))
    t1 = time.time()
    for n, fn in NULLS.items():
        draws = []
        for k in range(K):
            xk = fn(Pf, M, rng); draws.append(sig(xk, M))
            if k == 0 and n in ("N3a", "N5a"):
                x0 = xk
        out["nulls"][n] = draws
        if n in ("N3a", "N5a"):    # run pipeline on a null draw as if it were a real frame
            pseudo = sig(x0, M); cd = [sig(fn(x0, M, rng), M) for _ in range(K)]
            out["calib"][n] = dict(real=pseudo, nulls=cd)
    out["t_tier1"] = t1 - t0; out["t_nulls"] = time.time() - t1
    return out

if __name__ == "__main__":
    t = time.time()
    with Pool(18) as p: res = p.map(work, FR, chunksize=1)
    pickle.dump(res, open("/home/lucaswiman/personal/scrollprize/outputs/handwriting_score/tier1.pkl", "wb"))
    print(len(res), "frames", time.time() - t, "s; per-frame tier1", np.mean([r["t_tier1"] for r in res]), "nulls", np.mean([r["t_nulls"] for r in res]))
