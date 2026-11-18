"""E3 full analysis over levels. usage: e3_full.py LEVEL... (requires e3_score.py run on the same levels)"""
import sys, pickle, numpy as np, cv2, torch, torch.nn as nn, torchvision
from scipy.stats import binomtest, spearmanr
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import e1_core as E
from e3_score import boxes
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E3"; BL = 5.12; levels = sys.argv[1:]
d = pickle.load(open(f"{O}/e3_scores.pkl", "rb")); res = d["res"]; W = np.load(f"{O}/work_maps.npz"); cb, nb = boxes()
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
def d2(name, blur):
    P = W[name].astype(np.float32) / 255; out = []
    for y, x, s in nb:
        f = np.ascontiguousarray(P[y:y + s, x:x + s])
        if blur > 0: f = cv2.GaussianBlur(f, (0, 0), blur)
        out.append(logit(E.rank_maps_eq(f, np.ones(f.shape, bool))[1]))
    return np.array(out)
def lapvar(name):
    P = W[name].astype(np.float32) / 255
    return np.array([cv2.Laplacian(np.ascontiguousarray(P[y:y + s, x:x + s]), cv2.CV_32F).var() for y, x, s in nb])
def cov(name):
    g = lambda k, b=0.0: np.array([f[b][k] for f in res[name]["n"]], float)
    return dict(ink=g("ink"), wH=g("wH"), ncomp=g("ncomp"), lap=lapvar(name))
def stat(a, b, label, rows):
    dd = a - b; w, l = int((dd > 0).sum()), int((dd < 0).sum()); p = binomtest(w, w + l, .5, alternative="greater").pvalue if w + l else 1.0
    rows.append(f"| {label} | {a.mean():.4f} | {b.mean():.4f} | {dd.mean()/a.std():+.2f} | {w}/{len(dd)} ({w/len(dd):.0%}) | {p:.2g} |")
def resid(y, X):
    X = np.column_stack([np.ones(len(y)), (X - X.mean(0)) / X.std(0)]); return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
out = ["| level | measure | mean base | mean lvl | mean diff (SD of base) | base wins | sign p |", "|---|---|---|---|---|---|---|"]
cvb = cov("baseline"); extra = []
base_d2 = {b: d2("baseline", b) for b in (0.0, BL)}
for lv in levels:
    rows = []
    for b in (0.0, BL): stat(base_d2[b], d2(lv, b), f"D2 blur {b}", rows)
    for b in (0.0, BL):
        stat(np.array([f[b]["B2"] for f in res["baseline"]["n"]]), np.array([f[b]["B2"] for f in res[lv]["n"]]), f"B2 blur {b}", rows)
        stat(np.array([f[b]["B1"] for f in res["baseline"]["c"]]), np.array([f[b]["B1"] for f in res[lv]["c"]]), f"B1 ctx (9) blur {b}", rows)
    dr = np.array(res["baseline"]["r_n"]) - np.array(res[lv]["r_n"]); drc = np.array(res["baseline"]["r_c"]) - np.array(res[lv]["r_c"])
    out += [f"| {lv} | {r}" .replace("| ", "| ", 1) if False else f"| {lv} {r.split('|',1)[0].strip()} |" + r.split("|", 1)[1] for r in rows]
    out.append(f"| {lv} | truth: Pearson vs official, global {res['baseline']['r_global']:.4f} -> {res[lv]['r_global']:.4f}; native frames falling {(dr>0).mean():.0%}, mean drop {dr.mean():.3f}; context drop {drc.mean():.3f} | | | | | |")
    cvl = cov(lv); D = {k: cvb[k] - cvl[k] for k in cvb}; Xm = np.column_stack([D[k] for k in ("ink", "wH", "ncomp", "lap")])
    for b in (0.0, BL):
        dd = base_d2[b] - d2(lv, b)
        cor = {k: spearmanr(dd, D[k])[0] for k in D}; raw = spearmanr(dd, dr)[0]
        rr = np.corrcoef(resid(dd, Xm), resid(dr, Xm))[0, 1]
        extra.append(f"- {lv}, D2 blur {b}: Spearman of D2 diff with cov diffs {({k: round(v, 2) for k, v in cor.items()})}; with Pearson drop {raw:+.2f}; partial corr with Pearson drop given the 4 covariates {rr:+.2f}")
    extra.append(f"- {lv} mean covariate diffs (base-lvl): " + ", ".join(f"{k} {D[k].mean():+.4f}" for k in D))
txt = "\n".join(out + [""] + extra); open(f"{O}/results_full.md", "w").write(txt); print(txt)
