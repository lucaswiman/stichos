"""Build one benchmark of real ink maps with label truth, for comparing scorers on identical inputs.
Group s1 (Scroll 1 crop, 64 overlapping 1 cm frames): E4 sweep (24 settings), E5 tuning maps (8 new), E3 handicaps (input noise 20/40, depth shift 12).
Group o3 (48 frames on PHerc 0814 / 0841 / 0009B): E6 sweep of the public 9 um model (23 settings), L3 checkpoint ladder (10 models).
Per map and frame: P (working-resolution probability, resized to 192), S (blur-0 soft rank map, 192), AP vs ink labels (nan if the frame has too few labels).
-> outputs/scoring_eval/HW/bench_{s1,o3}.npz"""
import sys, os, glob, json, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from e3_score import boxes, load_work
import l3_score as L
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval"
def job(a):
    P, M = a
    S = cv2.resize(E.rank_maps_eq(P, M)[1], (192, 192), interpolation=cv2.INTER_LINEAR)
    return S.astype(np.float16), cv2.resize(P, (192, 192), interpolation=cv2.INTER_LINEAR).astype(np.float16)
if __name__ == "__main__":
    pl = Pool(16); _, nb = boxes(); names, src, Ss, Ps, APs = [], [], [], [], []
    for tag, d in (("E4", f"{O}/E4"), ("E5", f"{O}/E5"), ("E3", f"{O}/HW/e3")):
        for f in sorted(glob.glob(f"{d}/maps/*.png")):
            n = os.path.basename(f)[:-4]
            if tag == "E5" and n in ("base128", "base256"): continue
            P = load_work(f); r = pl.map(job, [(np.ascontiguousarray(P[y:y + s, x:x + s]), np.ones((s, s), bool)) for y, x, s in nb], chunksize=4)
            T = json.load(open(f"{d}/truth/{n}.json"))["frames_n"]
            names.append(n); src.append(tag); Ss.append(np.stack([a for a, _ in r])); Ps.append(np.stack([b for _, b in r])); APs.append([t.get("AP", np.nan) for t in T]); print(tag, n, flush=True)
    np.savez(f"{O}/HW/bench_s1.npz", names=np.array(names), src=np.array(src), S=np.stack(Ss), P=np.stack(Ps), AP=np.array(APs, np.float64), M=np.ones((64, 192, 192), bool))
    fr = json.load(open(L.O / "frames.json")); VAL = np.load(L.O / "frame_valid.npy"); LAB = np.load(L.O / "frame_lab.npy"); names, src, Ss, Ps, APs = [], [], [], [], []
    M192 = np.stack([cv2.resize(VAL[i].astype(np.float32), (192, 192), interpolation=cv2.INTER_AREA) > 0.5 for i in range(len(fr))])
    for tag, d in (("E6", f"{O}/E6"), ("L3", f"{O}/L3")):
        for f in sorted(glob.glob(f"{d}/maps/*.npy")):
            n = os.path.basename(f)[:-4]; PP = np.load(f); jobs = []
            for i, q in enumerate(fr):
                W = L.work(PP[i], q["pitch"]); jobs.append((W, cv2.resize(VAL[i].astype(np.float32), W.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5))
            r = pl.map(job, jobs, chunksize=4)
            ap = [t["ap"] for t in json.load(open(f"{d}/truth/{n}.json"))["frames"]] if tag == "E6" else [L.truth(PP[i], LAB[i])["ap"] for i in range(len(fr))]
            names.append(("l3_" if tag == "L3" else "") + n); src.append(tag); Ss.append(np.stack([a for a, _ in r])); Ps.append(np.stack([b for _, b in r])); APs.append(ap); print(tag, n, round(float(np.mean(ap)), 4), flush=True)
    np.savez(f"{O}/HW/bench_o3.npz", names=np.array(names), src=np.array(src), S=np.stack(Ss), P=np.stack(Ps), AP=np.array(APs, np.float64), M=M192,
             seg=np.array([q["seg"] for q in fr]), scroll=np.array([("0814" if "814" in q["seg"] else "0841" if "841" in q["seg"] else "0009B") for q in fr]))
