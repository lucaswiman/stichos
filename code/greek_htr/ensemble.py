"""Ensemble eval: average softmax of several runs. ensemble.py OUTDIR RUN1 RUN2 ..."""
import sys, json, os, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/greek_htr")
import evaluate as E
from real_eval import real_eval
OUT, RUNS = sys.argv[1], sys.argv[2:]
os.makedirs(OUT, exist_ok=True)
cks = []
for r in RUNS:
    ck = E.load(r); cks.append((E.m, E.a, E.variant, E.unet))
def predict(x, tta=False):
    ps = []
    for m, a, v, u in cks:
        E.m, E.a, E.variant, E.unet = m, a, v, u
        ps.append(E.predict(x, tta=tta))
    return torch.stack(ps).mean(0)
res = {"members": [r.split("/")[-1] for r in RUNS]}
res.update(real_eval(predict, ck["letters"], OUT, "cuda"))
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, ensure_ascii=False))
# ---- letter-shape judge: score = max non-noise class prob; separability of real letters vs controls
import numpy as np
from sklearn.metrics import roc_auc_score
d = np.load("/home/lucaswiman/personal/scrollprize/data/greek_htr/eval_real.npz")
X = torch.from_numpy(d["X"]).float().unsqueeze(1).cuda(); Yr = d["Y"]
names = d["names"]; isl = np.array([n.startswith("s1") for n in names])
asym = np.array([ck["letters"][y] in set("ΡΕϹΝΚΓΒΖ") for y in Yr])
g = torch.Generator().manual_seed(7); T = 4; t = 32
tiles = X.unfold(2, t, t).unfold(3, t, t).reshape(len(X), 1, 16, t, t)
perm = torch.stack([torch.randperm(16, generator=g) for _ in range(len(X))]).cuda()
Xs = torch.stack([tiles[i, :, perm[i]] for i in range(len(X))]).reshape(len(X), 1, 4, 4, t, t).permute(0, 1, 2, 4, 3, 5).reshape(len(X), 1, 128, 128)
sets = {"real": X[isl], "shuffled": Xs, "mirror_asym": X.flip(3)[asym], "blank": torch.from_numpy(d["blank"]).float().unsqueeze(1).cuda(), "blobblank": torch.from_numpy(d["blobblank"]).float().unsqueeze(1).cuda()}
J = {}
for tta in (False, True):
    sc = {k: predict(v, tta=tta)[:, :-1].max(1).values.cpu().numpy() for k, v in sets.items()}
    for k in sets:
        if k == "real": continue
        y = np.r_[np.ones(len(sc["real"])), np.zeros(len(sc[k]))]
        J[f"auc_real_vs_{k}{'_tta' if tta else ''}"] = round(float(roc_auc_score(y, np.r_[sc["real"], sc[k]])), 3)
    for th in (0.3, 0.5):
        J[f"accept@{th}{'_tta' if tta else ''}"] = {k: round(float((v > th).mean()), 3) for k, v in sc.items()}
print(json.dumps(J, ensure_ascii=False)); res["judge"] = J
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, ensure_ascii=False)
