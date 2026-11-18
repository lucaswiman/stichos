"""E6 scores (NO truth) per config map: D2 blur 0/5.12, B2, ink, ncomp, lapvar, saturation stats. usage: e6_score.py [--dir D] NAME...  -> D/scores/NAME.pkl"""
import sys, json, pickle, os, numpy as np, cv2, torch
from multiprocessing import Pool
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import l3_score as S, e1_core as E
R = S.R; L3 = S.O; BL = S.BL
if __name__ == "__main__":
    a = sys.argv[1:]; O = f"{R}/outputs/scoring_eval/E6"
    if a and a[0] == "--dir": O = a[1]; a = a[2:]
    fr = json.load(open(L3 / "frames.json")); VAL = np.load(L3 / "frame_valid.npy"); dev = torch.device(os.environ.get("E6_DEV", "cuda")); NF = int(os.environ.get("E6_NF", 48)); fr = fr[:NF]; ms = S.load_d2(dev); os.makedirs(f"{O}/scores", exist_ok=True)
    for name in a:
        if os.path.exists(f"{O}/scores/{name}.pkl"): continue
        PP = np.load(f"{O}/maps/{name}.npy"); out = dict(d2_0=[], d2_5=[], cov=[], b2_0=[], b2_5=[]); jobs = []
        for i, f in enumerate(fr):
            W = S.work(PP[i], f["pitch"]); M = cv2.resize(VAL[i].astype(np.float32), W.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5
            out["cov"].append(S.thr_stats(W, M) | dict(ink_native=float((PP[i] > .5).mean()), std=float(PP[i].astype(np.float32).std()), lapvar=float(cv2.Laplacian(W, cv2.CV_32F).var())))
            for b, k in ((0, "d2_0"), (BL, "d2_5")):
                Pb = cv2.GaussianBlur(W, (0, 0), b) if b > 0 else W
                out[k].append(S.logit(ms, E.rank_maps_eq(Pb, M)[1], dev))
            jobs += [(W, M, 0.0), (W, M, BL)]
        with Pool(8) as pl: r = pl.map(S.b2job, jobs)
        out["b2_0"] = r[0::2]; out["b2_5"] = r[1::2]
        pickle.dump(out, open(f"{O}/scores/{name}.pkl", "wb")); print("scored", name, "D2", np.mean(out["d2_0"]), flush=True)
