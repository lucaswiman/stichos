"""D3 training data (CPU). Writes outputs/scorer_loss/D3/d3_data.npz (+ l3_ap.json). Nothing from the exclusion zone."""
import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/handwriting_score")
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from multiprocessing import Pool
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
import e1_core as E
from hs_core import NULLS
R = "/home/lucaswiman/personal/scrollprize"; D3 = f"{R}/outputs/scorer_loss/D3"
D = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz"); Pn, Mn, LAB = D["Pn"].astype(np.float32), D["Mn"], D["label"]
rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); panels = sorted(set(r["panel_or_segment"] for r in rows)); pid = np.array([panels.index(r["panel_or_segment"]) for r in rows])
wt = np.array([r["weight"] for r in rows], np.float32)
def r192(P): return cv2.resize(P.astype(np.float32), (192, 192), interpolation=cv2.INTER_LINEAR)
DEG = ["noise0.2", "noise0.4", "alpha0.5", "alpha0.75", "drop0.5", "blur6", "blur13"]; COS = ["gamma0.5", "gamma2", "sigmoid12", "scale0.5", "unsharp", "erode1", "dilate1"]
def job(i):
    P, M = Pn[i], Mn[i]; out = {"clean": r192(P)}
    if LAB[i]:
        for n, nm in enumerate(("N3a", "N5a")): out[nm] = r192(NULLS[nm](P, M, np.random.default_rng(31 * i + n)))
        null = NULLS["N5a"](P, M, np.random.default_rng(777 + i))
        for k, nm in enumerate(DEG + COS):
            rng = np.random.default_rng(5000 + i * 31 + k)
            out[nm] = r192(E.photo(nm, P, M, rng, null if nm.startswith("alpha") else None))
    return out
if __name__ == "__main__":
    with Pool(16) as p: res = p.map(job, range(len(Pn)), chunksize=4)
    PS = []; abs_ = []; pairs = []   # abs: (idx, y, w, grp, typ, msrc); pairs: (a, b, tgt, w, grp, typ, msrc, ctype)
    types = []
    def T(n):
        if n not in types: types.append(n)
        return types.index(n)
    def add(P): PS.append(P.astype(np.float16)); return len(PS) - 1
    rng = np.random.default_rng(0)
    for i, o in enumerate(res):
        c = add(o["clean"]); abs_.append((c, float(LAB[i]), wt[i], pid[i], T("limegs"), i))
        if LAB[i]:
            for nm in ("N3a", "N5a"): abs_.append((add(o[nm]), 0., 1., pid[i], T("null_" + nm), i))
            for nm in DEG: pairs.append((c, add(o[nm]), 0.95, 1., pid[i], T("deg_" + nm), i, -1))
            for nm in COS:
                a, b = (c, add(o[nm])) if rng.random() < .5 else (add(o[nm]), c); pairs.append((a, b, 0.5, 1., pid[i], T("cos_" + nm), i, -1))
    # L3
    fr = json.load(open(f"{R}/outputs/scoring_eval/L3/frames.json")); lab = np.load(f"{R}/outputs/scoring_eval/L3/frame_lab.npy")
    segs = sorted(set(f["seg"] for f in fr)); TRAIN_SEGS = ["full-814-native-acw-20260921-w058", "full-814-native-acw-20260921-w031", "full-841-native-acw-20260921-w045"]
    names = ["main_s10", "main_s30", "main_s80", "main_s200", "main_s450", "main_s800", "main_s1200", "frac10", "noise25", "half"]
    maps = {n: np.load(f"{R}/outputs/scoring_eval/L3/maps/{n}.npy") for n in names}
    for n in ("public", "s1200"):
        for k in ("real", "shuf"):
            try: maps[f"x_{n}_{k}"] = np.load(f"{D3}/l3x_{n}_{k}.npy")
            except Exception as e: print("missing", n, k)
    def ap(P, f):
        l = lab[f][::4, ::4]; m = l > 0; return float(average_precision_score((l[m] == 2).astype(int), P[::4, ::4][m].astype(np.float32))) if (l[m] == 2).any() and (l[m] == 1).any() else np.nan
    AP = {n: [ap(maps[n][f], f) for f in range(48)] for n in maps if not n.endswith("shuf")}
    json.dump(dict(ap=AP, seg=[f["seg"] for f in fr], train_segs=TRAIN_SEGS), open(f"{D3}/l3_ap.json", "w"))
    r_ = lambda P: cv2.resize(P.astype(np.float32), (192, 192), interpolation=cv2.INTER_AREA)
    cand = [n for n in AP if n != "x_s1200_real"]   # x_s1200_real duplicates main_s1200
    sat = ("main_s10", "main_s30"); late = ("main_s200", "main_s450", "main_s800", "main_s1200", "half", "frac10", "noise25")
    ntr = 0
    for f in range(48):
        if fr[f]["seg"] not in TRAIN_SEGS: continue
        idx = {n: add(r_(maps[n][f])) for n in cand}; ntr += 1
        for ai, a in enumerate(cand):
            for b in cand[ai + 1:]:
                if a in sat and b in sat: continue
                if (a in sat and b in late) or (b in sat and a in late): w, l = (b, a) if a in sat else (a, b); pairs.append((idx[w], idx[l], 0.95, 1., -1, T("l3sat"), -1, -1)); continue
                g = AP[a][f] - AP[b][f]
                if not np.isfinite(g) or abs(g) < 0.03: continue
                tg = 0.9 if abs(g) >= 0.05 else 0.75; w, l = (a, b) if g > 0 else (b, a)
                pairs.append((idx[w], idx[l], tg, 1., -1, T("l3ap" if "x_public" not in (a, b) else "l3pub"), -1, -1))
        for n in ("public", "s1200"):
            if f"x_{n}_shuf" in maps: abs_.append((add(r_(maps[f"x_{n}_shuf"][f])), 0., 1., -1, T(f"shufct_{n}"), -1))
        # real-CT maps are in `cand` as x_public_real
    print("L3 train frames", ntr, "maps", len(PS), "abs", len(abs_), "pairs", len(pairs), "types", types)
    gk = {k: {} for k in (2, 3)}
    for k in (2, 3):
        for f, (tr, te) in enumerate(GroupKFold(k).split(pid, groups=pid)):
            for p in set(pid[te]): gk[k][int(p)] = f
    fold = {k: np.array([gk[k][int(p)] for p in range(len(panels))]) for k in (2, 3)}
    A = np.array(abs_, dtype=np.float64); Pa = np.array(pairs, dtype=np.float64)
    np.savez(f"{D3}/d3_data.npz", PS=np.stack(PS), MS=Mn.astype(bool) if False else np.stack([cv2.resize(m.astype(np.uint8), (192, 192), interpolation=cv2.INTER_NEAREST) for m in Mn]).astype(bool), abs=A, pairs=Pa,
             types=np.array(types), fold3=fold[3], fold2=fold[2], panels=np.array(panels), pid=pid, label=LAB)
    json.dump(dict(fold3={panels[p]: int(f) for p, f in enumerate(fold[3])}, fold2={panels[p]: int(f) for p, f in enumerate(fold[2])}), open(f"{D3}/folds.json", "w"), indent=1)
