"""Ensemble eval with the unchanged greek_htr real_eval protocol + the ensemble.py judge AUCs.
python ens_eval.py NAME RUN1 RUN2 ...   -> outputs/hs_v2/ens/NAME/{results.json,real_eval.png}"""
import sys, os, json, math, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/greek_htr"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_eval import real_eval
from msdet import Ens
from sklearn.metrics import roc_auc_score
NAME, RUNS = sys.argv[1], sys.argv[2:]
OUT = f"/home/lucaswiman/personal/scrollprize/outputs/hs_v2/ens/{NAME}"; os.makedirs(OUT, exist_ok=True)
FLIP = os.environ.get("FLIP") == "1"
E = Ens(RUNS, flip=FLIP)
@torch.no_grad()
def predict(x, tta=False):
    if not tta: return E.probs(x).mean(0)
    ps = []
    for ang in (-40, -20, 0, 20, 40):
        for sc in (0.9, 1.0, 1.1):
            a = math.radians(ang); A = torch.tensor([[math.cos(a) / sc, -math.sin(a) / sc, 0], [math.sin(a) / sc, math.cos(a) / sc, 0]], device=x.device).expand(len(x), 2, 3)
            ps.append(E.probs(F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False)).mean(0))
    return torch.stack(ps).mean(0)
res = {"members": RUNS, "flip_invariant": FLIP}; res.update(real_eval(predict, E.letters, OUT, "cuda"))
d = np.load("/home/lucaswiman/personal/scrollprize/data/greek_htr/eval_real.npz")
X = torch.from_numpy(d["X"]).float().unsqueeze(1).cuda(); Yr = d["Y"]; names = d["names"]
isl = np.array([n.startswith("s1") for n in names]); asym = np.array([E.letters[y] in set("ΡΕϹΝΚΓΒΖ") for y in Yr])
g = torch.Generator().manual_seed(7); t = 32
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
res["judge"] = J
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, ensure_ascii=False)
print(NAME, {k: res[k] for k in ("all_s1_acc", "all_s1_acc_tta", "reg_Τ", "reg_Σ", "mirror_asym_letter_rate", "mirror_asym_same_label", "shuffled_letter_rate")}, J["auc_real_vs_shuffled"], J["auc_real_vs_mirror_asym"])
