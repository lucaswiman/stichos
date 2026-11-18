"""Multi-scale ensemble A1 on every LimeGS window (1 cm native frame, H=64, letter heights 0.6-2.5 H), input = rank soft
map S (hs_core.rank_maps), theta=0 (Scroll 1 panels are upright). Real frame at mirror=0 and mirror=1 (handedness
evidence) and theta=180 (orientation check); nulls N3a/N4/N5a (K draws) at mirror=0 only (mirror is NOT a null here).
python limegs_A1.py K [limit]"""
import sys, os, time, pickle, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/handwriting_score"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hs_core import rank_maps, NULLS
import msdet
R = "/home/lucaswiman/personal/scrollprize"
K = int(sys.argv[1]); LIM = int(sys.argv[2]) if len(sys.argv) > 2 else None
MEMBERS = ["A_plain", "B_curriculum", "C_realbg", "F_curriculum_center", "I_realbg_hn", "J_center_hn", "K_center_hnlite", "L_realbg_hnlite"]
MEMBERS = [m for m in MEMBERS if os.path.exists(msdet.run_path(m))]
E = msdet.Ens(MEMBERS); ix = E.index
SUB = {"OLD": ix(msdet.OLD), "B_only": ix(["B_curriculum"])}
for name, mem in (("NEW", msdet.OLD + ["I_realbg_hn", "J_center_hn"]), ("NEW_KL", msdet.OLD + ["K_center_hnlite", "L_realbg_hnlite"]),
                  ("NEW_ALL", MEMBERS), ("HN", ["I_realbg_hn", "J_center_hn", "K_center_hnlite", "L_realbg_hnlite"])):
    if all(m in MEMBERS for m in mem): SUB[name] = ix(mem)
D = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz"); Pn, Mn = D["Pn"], D["Mn"]
H = 64
def strip(r): return {k: {kk: vv for kk, vv in v.items() if kk != "dets"} for k, v in r.items()}
out = []; t0 = time.time()
N = len(Pn) if LIM is None else LIM
for i in range(N):
    Pf = Pn[i].astype(np.float32); M = Mn[i]; rng = np.random.default_rng(5000 + i)
    S = rank_maps(Pf, M)[1]
    r = dict(i=i, members=MEMBERS)
    r["m0"] = msdet.detect(E, S, M, H, SUB, mirror=0)
    r["m1"] = msdet.detect(E, S, M, H, SUB, mirror=1)
    r["r180"] = strip(msdet.detect(E, S, M, H, SUB, theta=180))
    r["nulls"] = {n: [strip(msdet.detect(E, rank_maps(fn(Pf, M, rng), M)[1], M, H, SUB)) for _ in range(K)] for n, fn in NULLS.items()}
    out.append(r)
    if i % 20 == 0:
        print(i, round(time.time() - t0, 1), {k: round(v["T10"], 2) for k, v in r["m0"].items()}, flush=True)
        pickle.dump(out, open(f"{R}/outputs/hs_v2/limegs_A1{'_test' if LIM else ''}.pkl", "wb"))
pickle.dump(out, open(f"{R}/outputs/hs_v2/limegs_A1{'_test' if LIM else ''}.pkl", "wb"))
print("done", N, time.time() - t0)
