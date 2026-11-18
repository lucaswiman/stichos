"""Post hoc on E6: does D2's agreement with labels depend on how legible the baseline map is? (Not pre-registered.)"""
import json, glob, pickle, os, itertools, numpy as np
R = "/home/lucaswiman/personal/scrollprize/outputs/scoring_eval"; O = f"{R}/E6"
fr = json.load(open(f"{R}/L3/frames.json")); scroll = np.array(["0814" if "814" in f["seg"] else "0841" if "841" in f["seg"] else "0009B" for f in fr])
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{O}/scores/*.pkl"))
D = np.array([pickle.load(open(f"{O}/scores/{n}.pkl", "rb"))["d2_0"] for n in names]); A = np.array([[x["ap"] for x in json.load(open(f"{O}/truth/{n}.json"))["frames"]] for n in names])
b = names.index("base"); print("configs", len(names), "frames", D.shape[1])
def conc(idx, thr=0.01):
    d = D[:, idx].mean(1); a = A[:, idx].mean(1); n = k = 0
    for i, j in itertools.combinations(range(len(names)), 2):
        if abs(a[i] - a[j]) >= thr: n += 1; k += (d[i] - d[j]) * (a[i] - a[j]) > 0
    return k / max(n, 1), n
print("per scroll: mean baseline D2 / mean baseline AP / concordance")
for s in ("0814", "0841", "0009B"):
    idx = np.where(scroll == s)[0]; c, n = conc(idx); print(f"  {s}: D2 {D[b, idx].mean():+.2f}  AP {A[b, idx].mean():.3f}  concordance {c:.3f} ({n})  frames with base D2>0: {(D[b, idx] > 0).sum()}/16")
order = np.argsort(-D[b]); print("frames split by baseline D2 (thirds of 16):")
for name, idx in (("top", order[:16]), ("middle", order[16:32]), ("bottom", order[32:])):
    c, n = conc(idx); c3, n3 = conc(idx, 0.03)
    print(f"  {name}: base D2 {D[b, idx].mean():+.2f} (range {D[b, idx].min():+.2f}..{D[b, idx].max():+.2f}), base AP {A[b, idx].mean():.3f}, concordance {c:.3f} ({n}); at |dAP|>=0.03: {c3:.3f} ({n3}); scrolls {dict(zip(*np.unique(scroll[idx], return_counts=True)))}")
order = np.argsort(-A[b]); print("frames split by baseline AP (thirds):")
for name, idx in (("top", order[:16]), ("middle", order[16:32]), ("bottom", order[32:])):
    c, n = conc(idx); print(f"  {name}: base AP {A[b, idx].mean():.3f}, base D2 {D[b, idx].mean():+.2f}, concordance {c:.3f} ({n})")
for thr in (0.01, 0.02, 0.03, 0.05):
    c, n = conc(np.arange(48), thr); print(f"all frames, |dAP|>={thr}: {c:.3f} ({n})")
# per-frame: within each frame, does D2 order configs like AP? (Spearman per frame), vs baseline D2
from scipy.stats import spearmanr
rho = np.array([spearmanr(D[:, f], A[:, f]).statistic for f in range(48)])
print("per-frame Spearman(D2, AP) over configs: mean %.2f; frames with base D2>-3: %.2f (n=%d); base D2<=-3: %.2f (n=%d); corr(rho, base D2) = %.2f" % (rho.mean(), rho[D[b] > -3].mean(), (D[b] > -3).sum(), rho[D[b] <= -3].mean(), (D[b] <= -3).sum(), spearmanr(rho, D[b]).statistic))
