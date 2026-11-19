"""Does the reader improve once it has seen this scribe's letters? (2026-11-19)
Leave-one-region-out on the 161 verified Scroll 1 letters (standard map, told where each letter is): a logistic regression on the frozen
letter classifiers' features is fitted on the letters of the other five regions (with shifted / rescaled copies) and combined with the
classifiers' own posterior. Reports letters identified: classifiers alone, hand-fitted layer alone, both combined.
usage: hand_adapt.py [map_name=path_template_with_{reg}]   (default: the standard map)"""
import sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/letters_truth"
sys.path.insert(0, f"{R}/code/greek_htr"); sys.path.insert(0, f"{R}/code/scorer_loss")
import evaluate as E, dense_lib as DL
from sklearn.linear_model import LogisticRegression
LET = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"); dev = "cuda"
T = [t for t in json.load(open(f"{O}/truth.json")) if t["ed_status"] in ("r", "u")]; regs = sorted(set(t["reg"] for t in T))
tmpl = sys.argv[1].split("=", 1)[1] if len(sys.argv) > 1 else None
img = {r: (np.load(tmpl.format(reg=r)).astype(np.float32) if tmpl else DL.canon(r)) for r in regs}
M = []
for r in ["A_plain", "B_curriculum", "C_realbg", "F_curriculum_center"]: E.load(f"{R}/outputs/greek_htr/runs/{r}"); M.append((E.m, E.a, E.variant, E.unet))
def win(im, cx, cy, s):
    Mx = np.float32([[128 / s, 0, 64 - cx * 128 / s], [0, 128 / s, 64 - cy * 128 / s]]); return cv2.warpAffine(im, Mx, (128, 128), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
@torch.no_grad()
def feats(X):
    fs, ps = [], []
    for m, a, v, u in M:
        E.m, E.a, E.variant, E.unet = m, a, v, u; x = E.prep(X); body = nn.Sequential(*list(m.children())[:-1]); f = body(x).flatten(1); fs.append(F.normalize(f, dim=1)); ps.append(F.softmax(m.fc(f), 1))
    return torch.cat(fs, 1).cpu().numpy(), torch.stack(ps).mean(0).cpu().numpy()
rng = np.random.default_rng(0); y = np.array([LET.index(t["ed"]) for t in T]); reg = np.array([t["reg"] for t in T])
def crops(t, aug):
    cx, cy, s = (t["x0"] + t["x1"]) / 2, (t["y0"] + t["y1"]) / 2, 1.5 * max(t["x1"] - t["x0"], t["y1"] - t["y0"]); out = [win(img[t["reg"]], cx, cy, s)]
    for _ in range(aug): out.append(win(img[t["reg"]], cx + rng.normal(0, 0.06) * s, cy + rng.normal(0, 0.06) * s, s * rng.uniform(0.85, 1.2)))
    return out
AUG = 12; X0 = torch.from_numpy(np.stack([crops(t, 0)[0] for t in T]))[:, None].to(dev); F0, P0 = feats(X0)
XA = torch.from_numpy(np.stack([c for t in T for c in crops(t, AUG)[1:]]))[:, None].to(dev); FA, _ = feats(XA); yA = np.repeat(y, AUG); rA = np.repeat(reg, AUG)
base = P0[:, :24].argmax(1) == y; res = {}
for C in (0.3, 1.0, 3.0):
    lr_ok = np.zeros(len(T), bool); cb_ok = np.zeros(len(T), bool)
    for r in regs:
        te = reg == r; tr = rA != r; clf = LogisticRegression(C=C, max_iter=2000).fit(np.concatenate([FA[tr], F0[~te]]), np.concatenate([yA[tr], y[~te]]))
        pl = np.full((te.sum(), 24), 1e-4); pl[:, clf.classes_] = clf.predict_proba(F0[te]); lr_ok[te] = pl.argmax(1) == y[te]; cb_ok[te] = (np.log(pl) + np.log(P0[te][:, :24] + 1e-4)).argmax(1) == y[te]
    res[C] = (int(lr_ok.sum()), int(cb_ok.sum())); print(f"C={C}: hand-fitted layer alone {lr_ok.sum()} of {len(T)}, combined with the classifiers {cb_ok.sum()} of {len(T)}; by region combined:", {r: f"{int(cb_ok[reg == r].sum())}/{int((reg == r).sum())}" for r in regs})
print(f"classifiers alone: {base.sum()} of {len(T)};", {r: f"{int(base[reg == r].sum())}/{int((reg == r).sum())}" for r in regs})
json.dump(dict(n=len(T), alone=int(base.sum()), by_C={str(k): v for k, v in res.items()}), open(f"{O}/hand_adapt{'_' + sys.argv[1].split('=')[0] if tmpl else ''}.json", "w"))
