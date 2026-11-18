"""Reconstruct the two 192px soft-rank-map inputs of every judged pair exactly as the scorers saw them; check vs stored D2 scores.
Output outputs/fable_distill/pairs.npz: per set arrays XA,XB (n,192,192) float32, tA (P(A better) from judge), truthA (1/0/nan), frame group, side info.
A = nominally better candidate (E3 baseline, T2 1.129um map, L3 member_a)."""
import sys, json, pickle, csv, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scoring_eval")
import e1_core as E
from e3_score import boxes
from l3_score import work
O = f"{R}/outputs/fable_distill"
def soft(P, M): return cv2.resize(E.rank_maps_eq(np.ascontiguousarray(P.astype(np.float32)), M)[1], (192, 192), interpolation=cv2.INTER_LINEAR)
def ratings(fn): return {int(r["tile"]): int(r["rating"]) for r in csv.DictReader(open(fn))}
TG = {0: 0.95, 1: 0.7, 2: 0.3, 3: 0.05}  # P(left better)
def tA(rt, a_side, t): p = TG[rt[t]]; return p if a_side == "left" else 1 - p
out = {}
# E3
key = json.load(open(f"{R}/outputs/scoring_eval/E3/pairs_key/key.json")); rt = ratings(f"{R}/outputs/fable_labels/pairs.csv")
W = np.load(f"{R}/outputs/scoring_eval/E3/work_maps.npz"); cb, nb = boxes(); XA, XB, T, TR, G, L = [], [], [], [], [], []
for k in key:
    f = k["frame"]; y, x, s = nb[f]; M = np.ones((s, s), bool)
    fr = lambda n: soft(W[n][y:y + s, x:x + s].astype(np.float32) / 255, M)
    XA.append(fr("baseline")); XB.append(fr(k["level"])); t = int(k["tile"]); T.append(tA(rt, k["baseline_side"], t))
    TR.append(np.nan if k["level"] == "zshift12" else 1.0); G.append(f); L.append(k["level"])
out["E3"] = dict(XA=np.stack(XA), XB=np.stack(XB), t=np.array(T), truth=np.array(TR), group=np.array(G), label=np.array(L), rating=np.array([rt[int(k["tile"])] for k in key]), aside=np.array([k["baseline_side"] == "left" for k in key]))
# T2
key = json.load(open(f"{R}/outputs/scoring_eval/T2/pairs_key/key.json")); rt = ratings(f"{R}/outputs/fable_labels/pairs_T2.csv")
D = pickle.load(open(f"{R}/outputs/scoring_eval/T2/frames.pkl", "rb"))["n"]; XA, XB, T, TR, TR2, G = [], [], [], [], [], []
for k in key:
    i = k["frame_index"]; M = np.ones((190, 190), bool)
    XA.append(soft(D["p1"][i].astype(np.float32) / 255, M)); XB.append(soft(D["off"][i].astype(np.float32) / 255, M))
    t = int(k["tile"]); T.append(tA(rt, "right" if k["official_side"] == "left" else "left", t))  # A = p1 is on the side opposite official
    TR.append(1.0); l = D["lab"][i]; TR2.append(np.nan if "ap_off" not in l else float(l["ap_p1"] > l["ap_off"])); G.append(i)
out["T2"] = dict(XA=np.stack(XA), XB=np.stack(XB), t=np.array(T), truth=np.array(TR), truth2=np.array(TR2), group=np.array(G), rating=np.array([rt[int(k["tile"])] for k in key]), aside=np.array([k["official_side"] == "right" for k in key]))
# L3
key = json.load(open(f"{R}/outputs/scoring_eval/L3/pairs_key/key.json")); rt = ratings(f"{R}/outputs/fable_labels/pairs_L3.csv")
fr = json.load(open(f"{R}/outputs/scoring_eval/L3/frames.json")); VAL = np.load(f"{R}/outputs/scoring_eval/L3/frame_valid.npy")
S = {n: pickle.load(open(f"{R}/outputs/scoring_eval/L3/scores/{n}.pkl", "rb")) for n in {k[m] for k in key for m in ("member_a", "member_b")}}
MP = {n: np.load(f"{R}/outputs/scoring_eval/L3/maps/{n}.npy") for n in S}
XA, XB, T, TR, G, L = [], [], [], [], [], []
for k in key:
    f = k["frame"]; out_ = []
    for n in (k["member_a"], k["member_b"]):
        Wf = work(MP[n][f], fr[f]["pitch"]); M = cv2.resize(VAL[f].astype(np.float32), Wf.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5
        out_.append(soft(Wf, M))
    XA.append(out_[0]); XB.append(out_[1]); t = int(k["tile"]); T.append(tA(rt, k["a_side"], t))
    apa, apb = S[k["member_a"]]["truth"][f]["ap"], S[k["member_b"]]["truth"][f]["ap"]; TR.append(np.nan if apa == apb else float(apa > apb)); G.append(f); L.append(k["member_b"])
out["L3"] = dict(XA=np.stack(XA), XB=np.stack(XB), t=np.array(T), truth=np.array(TR), group=np.array(G), label=np.array(L), rating=np.array([rt[int(k["tile"])] for k in key]), aside=np.array([k["a_side"] == "left" for k in key]))
flat = {f"{s}_{k}": v for s, d in out.items() for k, v in d.items()}; np.savez(f"{O}/pairs.npz", **flat)
for s, d in out.items(): print(s, d["XA"].shape, "judge P(A)>.5:", (d["t"] > .5).mean(), "truth mean", np.nanmean(d["truth"]))
