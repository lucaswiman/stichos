"""Cache blur-0 soft rank maps (192 px) for every E4/E5 config map (64 native frames) and E6 config (48 frames), so several scorer arms
can be compared on identical inputs. -> outputs/scoring_eval/HW/cache_{e4,e5,e6}.npz"""
import sys, os, glob, json, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from e3_score import boxes, load_work
import l3_score as L
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval"
def job(a):
    P, M = a
    return cv2.resize(E.rank_maps_eq(P, M)[1], (192, 192), interpolation=cv2.INTER_LINEAR).astype(np.float16)
if __name__ == "__main__":
    pl = Pool(16); _, nb = boxes()
    for tag in ("e4", "e5"):
        names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{O}/{tag.upper()}/maps/*.png")); out = []
        for n in names:
            P = load_work(f"{O}/{tag.upper()}/maps/{n}.png")
            out.append(np.stack(pl.map(job, [(np.ascontiguousarray(P[y:y + s, x:x + s]), np.ones((s, s), bool)) for y, x, s in nb], chunksize=4))); print(tag, n, flush=True)
        np.savez(f"{O}/HW/cache_{tag}.npz", names=np.array(names), S=np.stack(out))
    fr = json.load(open(L.O / "frames.json")); VAL = np.load(L.O / "frame_valid.npy")
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{O}/E6/maps/*.npy")); out = []
    for n in names:
        PP = np.load(f"{O}/E6/maps/{n}.npy"); jobs = []
        for i, f in enumerate(fr):
            W = L.work(PP[i], f["pitch"]); jobs.append((W, cv2.resize(VAL[i].astype(np.float32), W.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5))
        out.append(np.stack(pl.map(job, jobs, chunksize=4))); print("e6", n, flush=True)
    np.savez(f"{O}/HW/cache_e6.npz", names=np.array(names), S=np.stack(out))
