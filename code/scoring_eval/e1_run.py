"""E1 runner. usage: e1_run.py OUT.pkl [fix=0|1] [nframes_per_class]"""
import sys, time, pickle, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from e1_core import *
R = "/home/lucaswiman/personal/scrollprize"
D = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz")
Pn, Mn, Pc, Mc, lab = D["Pn"], D["Mn"], D["Pc"], D["Mc"], D["label"]
K = 10
NUL_C, NUL_N = ["N3a", "N5a"], ["N4", "N5a"]   # applicable nulls per signal (limegs_analyze APPL)

def pick(npc):
    rng = np.random.default_rng(0)
    ok = Mc.mean((1, 2)) >= 0.8
    sel = []
    for c in (True, False):
        idx = np.where(ok & (lab == c))[0]; sel += sorted(rng.choice(idx, min(npc, len(idx)), replace=False).tolist())
    return sel

def work(args):
    i, fix = args; res = {}
    for t in TRANSFORMS:
        Pcx, Mcx = apply(t, Pc[i], Mc[i], i, "c"); Pnx, Mnx = apply(t, Pn[i], Mn[i], i, "n")
        r = dict(B1=sig(Pcx, Mcx, True, fix), B2=sig(Pnx, Mnx, False, fix))
        if t in ZSET:
            rng = np.random.default_rng(1000 + i)
            r["nullB1"] = {n: [sig(NULLS[n](Pcx, Mcx, rng), Mcx, True, fix) for _ in range(K)] for n in NUL_C}
            rng = np.random.default_rng(1000 + i)
            r["nullB2"] = {n: [sig(NULLS[n](Pnx, Mnx, rng), Mnx, False, fix) for _ in range(K)] for n in NUL_N}
        res[t] = r
    return i, res

if __name__ == "__main__":
    out, fix = sys.argv[1], int(sys.argv[2]); npc = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    sel = pick(npc); t0 = time.time(); R_ = {}
    with Pool(18) as p:
        for k, (i, r) in enumerate(p.imap_unordered(work, [(i, fix) for i in sel])):
            R_[i] = r
            if k % 10 == 0: print(k, round(time.time() - t0), flush=True)
    pickle.dump(dict(sel=sel, res=R_, fix=fix), open(out, "wb")); print("done", time.time() - t0)
