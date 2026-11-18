"""E2 prep: soft rank maps S (rank_maps_eq, 192 px) for the 678 native frames + N3a/N5a null draws of positives."""
import sys, json, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from hs_core import NULLS
R = "/home/lucaswiman/personal/scrollprize"
D = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz"); Pn, Mn, LAB = D["Pn"], D["Mn"], D["label"]
def soft(P, M):
    _, S = E.rank_maps_eq(P.astype(np.float32), M); return cv2.resize(S, (192, 192), interpolation=cv2.INTER_LINEAR)
def job(i):
    P, M = Pn[i].astype(np.float32), Mn[i]
    out = [soft(P, M)]
    if LAB[i]:
        for n, nm in enumerate(("N3a", "N5a")):
            rng = np.random.default_rng(31 * i + n); out.append(soft(NULLS[nm](P, M, rng), M))
    return out
if __name__ == "__main__":
    with Pool(18) as p: o = p.map(job, range(len(Pn)), chunksize=4)
    S = np.stack([x[0] for x in o]).astype(np.float32)
    idx = [i for i in range(len(o)) if len(o[i]) == 3]
    neg = np.stack([x for i in idx for x in o[i][1:]]).astype(np.float32); negsrc = np.repeat(idx, 2)
    np.savez(f"{R}/outputs/scoring_eval/E2/S192.npz", S=S, neg=neg, negsrc=negsrc); print(S.shape, neg.shape, S.mean())
