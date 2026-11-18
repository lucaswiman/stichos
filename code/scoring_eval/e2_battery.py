"""E1 battery on D2 (arm a), using for each frame the fold model that held it out. usage: e2_battery.py BLUR"""
import sys, pickle, numpy as np, torch, torch.nn as nn, torchvision, cv2
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
R = "/home/lucaswiman/personal/scrollprize"; blur = float(sys.argv[1]); E.BLUR = blur
d = pickle.load(open(f"{R}/outputs/scoring_eval/E1/e1_eq_b0.pkl", "rb")); sel = d["sel"]
D = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz"); Pn, Mn, lab = D["Pn"], D["Mn"], D["label"]
dev = torch.device("cuda"); fold_of = {}; models = {}
for f in range(5):
    for i in np.load(f"{R}/outputs/scoring_eval/E2/oof_a_te{f}.npy"): fold_of[int(i)] = f
    m = torchvision.models.resnet18(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1)
    m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt")); models[f] = m.to(dev).eval()
@torch.no_grad()
def logit(m, S):
    x = torch.from_numpy(cv2.resize(S, (192, 192), interpolation=cv2.INTER_LINEAR))[None, None].to(dev); l = 0
    for k in range(4):
        for fl in (False, True):
            v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l = l + m(v)[0, 0].item()
    return l / 8
def score(i, t):
    P, M = E.apply(t, Pn[i], Mn[i], i, "n")
    if blur > 0: P = cv2.GaussianBlur(P, (0, 0), blur)
    _, S = E.rank_maps_eq(P, M); return logit(models[fold_of[i]], S)
S = {t: np.array([score(i, t) for i in sel]) for t in E.TRANSFORMS}
sd = S["identity"].std(); pos = lab[sel]; a0 = roc_auc_score(pos, S["identity"])
out = [f"## D2 (arm a, OOF fold models) E1 battery, blur {blur}; {len(sel)} frames; logit SD {sd:.3f}; identity AUROC {a0:.3f}", "", "| transform | median abs d / SD | mean d (pos) | AUROC |", "|---|---|---|---|"]
for t in E.TRANSFORMS: out.append(f"| {t} | {np.median(np.abs(S[t]-S['identity']))/sd:.3f} | {(S[t]-S['identity'])[pos].mean():+.3f} | {roc_auc_score(pos, S[t]):.3f} |")
al = ["identity", "alpha0.25", "alpha0.5", "alpha0.75", "alpha1"]; M_ = np.array([S[t][pos] for t in al])
mono = np.mean(np.all(np.diff(M_, axis=0) <= 0, axis=0)); d0 = M_[0] - M_[1]; w, l = int((d0 > 0).sum()), int((d0 < 0).sum())
out += ["", f"- alpha means (pos): {[round(float(x.mean()),3) for x in M_]}; frames monotone non-increasing: {mono:.0%}", f"- alpha 0 vs .25: wins {w} losses {l} ties {int((d0==0).sum())} p={binomtest(w,w+l,.5,alternative='greater').pvalue:.3g}"]
d5 = M_[0] - M_[2]; out.append(f"- alpha 0 vs .5: wins {(d5>0).sum()} losses {(d5<0).sum()}")
for nm, ts in (("blur 0/3/6/13", ["identity", "blur3", "blur6", "blur13"]), ("noise 0/.1/.2/.4", ["identity", "noise0.1", "noise0.2", "noise0.4"]), ("drop 0/.25/.5", ["identity", "drop0.25", "drop0.5"])):
    m = [float(S[t][pos].mean()) for t in ts]; out.append(f"- {nm} mean logit (pos): {[round(x,3) for x in m]} monotone={all(np.diff(m)<0)}")
e25 = (S['alpha0.25'] - S['identity'])[pos].mean(); out.append(f"- alpha .25 effect (pos) {e25:+.3f}; quarter = {abs(e25)/4:.3f}")
open(f"{R}/outputs/scoring_eval/E2/battery_blur{blur}.md", "w").write("\n".join(out)); print("\n".join(out))
