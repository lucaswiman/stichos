"""Score D2 (5 fold models ensemble) on E3 native frames: baseline vs noise40."""
import sys, json, pickle, numpy as np, torch, torch.nn as nn, torchvision, cv2
from scipy.stats import binomtest
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from e3_score import boxes
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E3"; BL = 5.12
dev = torch.device("cuda"); ms = []
for f in range(5):
    m = torchvision.models.resnet18(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1)
    m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt")); ms.append(m.to(dev).eval())
@torch.no_grad()
def logit(S):
    x = torch.from_numpy(cv2.resize(S, (192, 192), interpolation=cv2.INTER_LINEAR))[None, None].to(dev); l = 0
    for m in ms:
        for k in range(4):
            for fl in (False, True):
                v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l += m(v)[0, 0].item()
    return l / 40
W = np.load(f"{O}/work_maps.npz"); cb, nb = boxes()
def sc(name, blur):
    P = W[name].astype(np.float32) / 255; out = []
    for y, x, s in nb:
        f = np.ascontiguousarray(P[y:y + s, x:x + s]); M = np.ones(f.shape, bool)
        if blur > 0: f = cv2.GaussianBlur(f, (0, 0), blur)
        out.append(logit(E.rank_maps_eq(f, M)[1]))
    return np.array(out)
key = {k["name"]: k for k in json.load(open(f"{O}/judge_noise40_key.json"))}
ans = dict(l.strip().split(": ") for l in open(f"{O}/judge_noise40_answers.txt"))
cons = []
for k in range(32):
    r = ["B" if ans[f"p{k:02d}_{o}"] == key[f"p{k:02d}_{o}"]["baseline_side"] else "H" for o in (0, 1)]
    if r[0] == r[1]: cons.append((key[f"p{k:02d}_0"]["frame"], r[0] == "B"))
res = pickle.load(open(f"{O}/e3_scores.pkl", "rb"))["res"]
dr = np.array(res["baseline"]["r_n"]) - np.array(res["noise40"]["r_n"])
for blur in (0.0, BL):
    a, b = sc("baseline", blur), sc("noise40", blur); d = a - b; sd = a.std()
    w, l = int((d > 0).sum()), int((d < 0).sum())
    ag = np.mean([(d[f] > 0) == bp for f, bp in cons if d[f] != 0])
    print(f"blur {blur}: mean logit base {a.mean():.3f} lvl {b.mean():.3f}; mean d {d.mean():+.3f} = {d.mean()/sd:+.2f} SD(base); base wins {w}/64 ({w/64:.0%}) losses {l} sign p={binomtest(w,w+l,.5,alternative='greater').pvalue:.3g}; "
          f"judge agreement (consistent n={len(cons)}) {ag:.0%} (judge baseline-pref {np.mean([bp for _,bp in cons]):.0%}); sign agreement with Pearson drop {np.mean(np.sign(d)==np.sign(dr)):.0%}")
