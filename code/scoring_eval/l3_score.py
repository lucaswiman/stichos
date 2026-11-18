"""Score ladder members on the held-out frames: truth (AP/AUROC/Dice) and automatic scores (D2, B2, ink, ncomp).
python l3_score.py NAME...  -> L3/scores/NAME.pkl
"""
import sys, json, pickle, numpy as np, cv2, torch, torch.nn as nn, torchvision
from pathlib import Path
from multiprocessing import Pool
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from hs_core import B2, WORK_UM
R = Path("/home/lucaswiman/personal/scrollprize"); O = R / "outputs/scoring_eval/L3"; BL = 5.12

def work(P, pitch):  # area-resample a 1024 px frame to the working resolution (letter height 64 px, 52.5 um/px)
    n = int(round(P.shape[0] * pitch / WORK_UM)); return cv2.resize(P.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)

def b2job(a):
    P, M, blur = a
    if blur > 0: P = cv2.GaussianBlur(P, (0, 0), blur)
    Bs, _ = E.rank_maps_eq(P, M); b = B2(Bs, M); lab, nc = ndi.label(Bs[0.18])
    return dict(B2=float(b["B2"]), wH=float(b["wH"]), ncomp_rank=int(nc))

def thr_stats(P, M):
    B = P > 0.5; lab, nc = ndi.label(B); return dict(ink=float(B[M].mean()), ncomp_thr=int(nc), meanP=float(P[M].mean()))

def load_d2(dev):
    ms = []
    for f in range(5):
        m = torchvision.models.resnet18(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1)
        m.load_state_dict(torch.load(R / f"outputs/scoring_eval/E2/oof_a_fold{f}.pt")); ms.append(m.to(dev).eval())
    return ms

@torch.no_grad()
def logit(ms, S, dev):
    x = torch.from_numpy(cv2.resize(S, (192, 192), interpolation=cv2.INTER_LINEAR))[None, None].to(dev); l = 0
    for m in ms:
        for k in range(4):
            for fl in (False, True):
                v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l += m(v)[0, 0].item()
    return l / 40

def truth(P, lab):
    m = lab > 0; y = lab[m] == 2; p = P[m].astype(np.float32)
    return dict(ap=average_precision_score(y, p), auc=roc_auc_score(y, p), dice05=2 * ((p > .5) & y).sum() / max(1, (p > .5).sum() + y.sum()), n=int(m.sum()), ink=int(y.sum()))

def main():
    fr = json.load(open(O / "frames.json")); LAB = np.load(O / "frame_lab.npy"); VAL = np.load(O / "frame_valid.npy")
    dev = torch.device("cuda"); ms = load_d2(dev); (O / "scores").mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        PP = np.load(O / "maps" / f"{name}.npy"); out = dict(truth=[], d2_0=[], d2_5=[], cov=[], b2_0=[], b2_5=[]); jobs = []
        for i, f in enumerate(fr):
            out["truth"].append(truth(PP[i], LAB[i]))
            W = work(PP[i], f["pitch"]); M = cv2.resize(VAL[i].astype(np.float32), W.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5
            out["cov"].append(thr_stats(W, M) | dict(ink_native=float((PP[i] > .5).mean()), lapvar=float(cv2.Laplacian(W, cv2.CV_32F).var())))
            for b, k in ((0, "d2_0"), (BL, "d2_5")):
                Pb = cv2.GaussianBlur(W, (0, 0), b) if b > 0 else W
                out[k].append(logit(ms, E.rank_maps_eq(Pb, M)[1], dev))
            jobs += [(W, M, 0.0), (W, M, BL)]
        with Pool(8) as pl: r = pl.map(b2job, jobs)
        out["b2_0"] = r[0::2]; out["b2_5"] = r[1::2]
        pickle.dump(out, open(O / "scores" / f"{name}.pkl", "wb")); print("scored", name, "AP", np.mean([t["ap"] for t in out["truth"]]), "D2", np.mean(out["d2_0"]), flush=True)

if __name__ == "__main__": main()
