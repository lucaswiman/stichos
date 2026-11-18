"""E4 scores per config map and frame: D2 (blur 0/5.12), B2, B1 (ctx), trivial baselines. Cache outputs/scoring_eval/E4/scores/NAME.json.
usage: e4_score.py [NAME...]"""
import sys, os, json, glob, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from e3_score import boxes, load_work, full_sig, BL
R = "/home/lucaswiman/personal/scrollprize"; O = os.environ.get("E4_DIR", f"{R}/outputs/scoring_eval/E4"); os.makedirs(f"{O}/scores", exist_ok=True)
cb, nb = boxes()
def fj(a):
    P, kind, blur = a
    return full_sig(P, np.ones(P.shape, bool), kind == "c", blur)
if __name__ == "__main__":
    names = sys.argv[1:] or sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{O}/maps/*.png"))
    pl = Pool(8)
    import torch, torch.nn as nn, torchvision
    import e1_core as E
    dev = torch.device("cuda"); ms = []
    for f in range(5):
        m = torchvision.models.resnet18(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1)
        m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt")); ms.append(m.to(dev).eval())
    @torch.no_grad()
    def logit(S):
        x = torch.from_numpy(cv2.resize(S, (192, 192), interpolation=cv2.INTER_LINEAR))[None, None].to(dev); l = 0
        for m in ms:
            for k in range(4):
                for fl in (False, True): v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l += m(v)[0, 0].item()
        return l / 40
    for name in names:
        p = f"{O}/scores/{name}.json"
        if os.path.exists(p): continue
        P = load_work(f"{O}/maps/{name}.png"); out = {}
        for kind, bx in (("n", nb), ("c", cb)):
            fr = [np.ascontiguousarray(P[y:y + s, x:x + s]) for y, x, s in bx]
            jobs = [(f, kind, b) for f in fr for b in (0.0, BL)]
            res = pl.map(fj, jobs, chunksize=2)
            rows = []
            for i, f in enumerate(fr):
                r = dict(lap=float(cv2.Laplacian(f, cv2.CV_32F).var()), frac_gt05=float((f > 0.5).mean()), std=float(f.std()))
                for bi, b in enumerate((0.0, BL)):
                    q = res[2 * i + bi]; r[f"b{b}"] = q
                    if kind == "n":
                        g = cv2.GaussianBlur(f, (0, 0), b) if b > 0 else f
                        r[f"D2_{b}"] = logit(E.rank_maps_eq(g, np.ones(g.shape, bool))[1])
                rows.append(r)
            out[kind] = rows
        json.dump(out, open(p, "w")); print(name, "scored", flush=True)
