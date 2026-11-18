"""E3 scoring: baseline vs handicapped canonical-model maps on identical frames. usage: e3_score.py LEVEL [LEVEL...]
Adopted scoring: rank_maps_eq (floor + deterministic tie-break), optional common blur (0.08H=5.12 px) on the map before ranking."""
import sys, pickle, json, numpy as np, cv2, tifffile, glob
from scipy import ndimage as ndi
from multiprocessing import Pool
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from hs_core import B1, B2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E3"
SC = 64 / 1400; Y0, X0, N = 3584, 14336, 12288
BL = 5.12

def load_work(path_or_arr):
    a = cv2.imread(path_or_arr, 0) if isinstance(path_or_arr, str) else path_or_arr
    n = int(round(N * SC)); return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

def official():
    f = glob.glob(f"{R}/data/official_pred_20230702185753/*.tif")[0]
    return tifffile.imread(f)[Y0:Y0 + N, X0:X0 + N]

def boxes():
    """3x3 context (2cm) and 8x8 native (1cm) frames, evenly spaced so they fit the crop (the spec's 5 mm / 2.5 mm strides
    overshoot the 29.5 mm crop for 3 and 8 positions: 3 x 5 mm + 20 mm = 30 mm)."""
    n = int(round(N * SC)); cs, ns = int(round(8333 * SC)), int(round(4167 * SC))
    c = [(int(round(i)), int(round(j)), cs) for i in np.linspace(0, n - cs, 3) for j in np.linspace(0, n - cs, 3)]
    nn = [(int(round(i)), int(round(j)), ns) for i in np.linspace(0, n - ns, 8) for j in np.linspace(0, n - ns, 8)]
    return c, nn

def full_sig(P, M, do_b1, blur):
    if blur > 0: P = cv2.GaussianBlur(P, (0, 0), blur)
    Bs, _ = E.rank_maps_eq(P, M)
    r = {}
    if do_b1: r["B1"] = float(B1(Bs, M)[0])
    else:
        b = B2(Bs, M); r["B2"] = float(b["B2"]); r["wH"] = float(b["wH"])
    lab, nc = ndi.label(Bs[0.18]); r["ncomp"] = int(nc); r["ink"] = float((P[M] > 0.5).mean())
    return r

def frame_job(a):
    P, M, kind, blur = a
    return full_sig(P, M, kind == "c", blur)

def ref_job(a):
    i, blur = a
    D = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz")
    r1 = full_sig(D["Pc"][i].astype(np.float32), D["Mc"][i], True, blur)["B1"] if D["Mc"][i].mean() >= 0.3 else np.nan
    r2 = full_sig(D["Pn"][i].astype(np.float32), D["Mn"][i], False, blur)["B2"] if D["Mn"][i].mean() >= 0.3 else np.nan
    return r1, r2

def reference(blur):
    import os; p = f"{O}/ref_blur{blur}.npz"
    if os.path.exists(p): z = np.load(p); return z["b1"], z["b2"]
    with Pool(18) as pl: out = pl.map(ref_job, [(i, blur) for i in range(678)], chunksize=4)
    b1 = np.array([o[0] for o in out]); b2 = np.array([o[1] for o in out])
    b1 = np.sort(b1[np.isfinite(b1) & (b1 > -0.5)]); b2 = np.sort(b2[np.isfinite(b2)]); np.savez(p, b1=b1, b2=b2); return b1, b2

def pct(x, ref): return np.searchsorted(ref, x, side="left") / len(ref)

if __name__ == "__main__":
    levels = sys.argv[1:]
    off = official(); maps = {"official": load_work(off), "baseline": load_work(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png")}
    for l in levels: maps[l] = load_work(f"{O}/pred_{l}.png")
    cb, nb = boxes(); n = maps["baseline"].shape[0]; print("work size", n, "boxes", len(cb), len(nb))
    M = np.ones((n, n), bool)
    refs = {b: reference(b) for b in (0.0, BL)}
    res = {}
    with Pool(18) as pl:
        for name, P in maps.items():
            jobs = [(np.ascontiguousarray(P[y:y + s, x:x + s]), np.ones((s, s), bool), "c", b) for (y, x, s) in cb for b in (0.0, BL)] + \
                   [(np.ascontiguousarray(P[y:y + s, x:x + s]), np.ones((s, s), bool), "n", b) for (y, x, s) in nb for b in (0.0, BL)]
            out = pl.map(frame_job, jobs, chunksize=2)
            res[name] = dict(c={b: out[2 * k + bi] for k in range(len(cb)) for bi, b in [(0, 0.0), (1, BL)]} if False else None)
            c = [dict(zip((0.0, BL), out[2 * k:2 * k + 2])) for k in range(len(cb))]
            nn = [dict(zip((0.0, BL), out[2 * len(cb) + 2 * k:2 * len(cb) + 2 * k + 2])) for k in range(len(nb))]
            res[name] = dict(c=c, n=nn)
            print(name, "done", flush=True)
    # truth axis: per-frame pearson with official + global
    def frame_r(P, boxes_):
        return [float(np.corrcoef(P[y:y + s, x:x + s].ravel(), maps["official"][y:y + s, x:x + s].ravel())[0, 1]) for (y, x, s) in boxes_]
    for name in maps:
        res[name]["r_c"] = frame_r(maps[name], cb); res[name]["r_n"] = frame_r(maps[name], nb)
        res[name]["r_global"] = float(np.corrcoef(cv2.resize(maps[name], (n // 2, n // 2), interpolation=cv2.INTER_AREA).ravel(), cv2.resize(maps["official"], (n // 2, n // 2), interpolation=cv2.INTER_AREA).ravel())[0, 1])
    pickle.dump(dict(res=res, boxes=(cb, nb), refs=refs), open(f"{O}/e3_scores.pkl", "wb"))
    np.savez(f"{O}/work_maps.npz", **{k: (v * 255).astype(np.uint8) for k, v in maps.items()})
