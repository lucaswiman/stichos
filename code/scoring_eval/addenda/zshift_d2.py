import sys, json, csv, numpy as np, cv2, torch, torch.nn as nn, torchvision
from scipy.stats import spearmanr
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
from e3_score import boxes, load_work, BL
import e1_core as E
R = "/home/lucaswiman/personal/scrollprize"
cb, nb = boxes(); dev = torch.device("cuda"); ms = []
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
P = load_work(f"{R}/outputs/scoring_eval/E3/pred_zshift12.png"); z = []
for y, x, s in nb:
    f = np.ascontiguousarray(P[y:y + s, x:x + s]); r = {}
    for b in (0.0, BL):
        g = cv2.GaussianBlur(f, (0, 0), b) if b > 0 else f
        r[f"D2_{b}"] = logit(E.rank_maps_eq(g, np.ones(g.shape, bool))[1])
    z.append(r)
json.dump(z, open(f"{R}/outputs/scoring_eval/T1/zshift_d2.json", "w"))
base = json.load(open(f"{R}/outputs/scoring_eval/E4/scores/base128.json"))["n"]
o = json.load(open(f"{R}/outputs/scoring_eval/T1/zshift_frames.json"))["n"]
ok = [r["frame"] for r in o if r["ok"]]; dap = np.array([o[i]["z12"] - o[i]["base"] for i in ok])
for b in (0.0, BL):
    k = f"D2_{b}"; dd = np.array([z[i][k] - base[i][k] for i in ok]); alld = np.array([z[i][k] - base[i][k] for i in range(64)])
    rho = spearmanr(dd, dap)
    print(f"{k}: mean dD2 all 64 frames %+.3f (shift higher in %d/64); labelled frames: Spearman(dD2,dAP) %+.2f p=%.3g" % (alld.mean(), (alld > 0).sum(), rho.statistic, rho.pvalue))
    for thr in (0.01, 0.02, 0.03):
        big = np.abs(dap) >= thr; ag = np.sign(dd[big]) == np.sign(dap[big])
        print(f"   |dAP|>={thr}: D2 sign agrees with labels in {ag.sum()}/{big.sum()}")
