"""A1 at theta in {0,90,180,270} (mirror=0) on real frames and nulls N3a,N4,N5a (K draws), classifier input = rank soft map S."""
import sys, os, time, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frames import *; from a1 import *
K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
CK = "B_curriculum"
OUT = "/home/lucaswiman/personal/scrollprize/outputs/handwriting_score"
net = Letter(f"{P}/outputs/greek_htr/runs/{CK}/model.pt")
aw, vw, S0 = load_working(); FR = cut_frames(aw, vw, S0)
res = []; t00 = time.time()
for f in FR:
    t0 = time.time(); y, x, sd = f["y"], f["x"], f["side"]
    Pf = aw[y:y+sd, x:x+sd] * vw[y:y+sd, x:x+sd]; M = vw[y:y+sd, x:x+sd]
    rng = np.random.default_rng(5000 + f["id"])
    r = dict(frame=f, ckpt=CK)
    r["real"] = detect(net, rank_maps(Pf, M)[1], M)
    r["nulls"] = {}
    for n, fn in NULLS.items():
        r["nulls"][n] = [detect(net, rank_maps(xk, M)[1], M) for xk in (fn(Pf, M, rng) for _ in range(K))]
    r["time"] = time.time() - t0; res.append(r)
    print(f["id"], round(r["time"], 1), {t: round(v["T10"], 2) for t, v in r["real"].items()}, flush=True)
    pickle.dump(res, open(f"{OUT}/a1.pkl", "wb"))
print("done", time.time() - t00)
