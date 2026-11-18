"""Fine-tune D2 fold models with pairwise RankNet loss (judge soft targets) + LimeGS BCE; evaluation helpers."""
import sys, json, copy, numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from scipy.stats import kendalltau
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/fable_distill")
from score import *
R = "/home/lucaswiman/personal/scrollprize"; OD = f"{R}/outputs/fable_distill"
Zs = np.load(f"{R}/outputs/scoring_eval/E2/S192.npz"); S_LG = Zs["S"]
rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); Y_LG = np.array([r["label"] == "positive" for r in rows]).astype(np.float32)
W_LG = np.array([r["weight"] for r in rows], np.float32); PANEL = np.array([r["panel_or_segment"] for r in rows])
FOLDS = list(GroupKFold(5).split(S_LG, Y_LG, PANEL))
PZ = np.load(f"{OD}/pairs.npz"); SETS = ["E3", "T2", "L3"]
def pairs(s, idx=None):
    d = {k: PZ[f"{s}_{k}"] for k in ("XA", "XB", "t", "truth", "group", "rating", "aside")}
    if s == "T2": d["truth2"] = PZ["T2_truth2"]
    if idx is not None: d = {k: v[idx] for k, v in d.items()}
    return d
def cat_pairs(ds): return {k: np.concatenate([d[k] for d in ds]) for k in ("XA", "XB", "t")}
def aug_lg(x):
    B = x.shape[0]; th = torch.rand(B, device=dev) * 2 * np.pi; sc = 0.8 + 0.2 * torch.rand(B, device=dev); fl = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    c, s = torch.cos(th) * sc, torch.sin(th) * sc
    A = torch.stack([torch.stack([c * fl, -s, torch.zeros_like(c)], 1), torch.stack([s * fl, c, torch.zeros_like(c)], 1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False, padding_mode="zeros")
def dihedral(x, k, fl):
    x = torch.rot90(x, k, (2, 3)); return x.flip(3) if fl else x

def finetune(P, lr, steps, seed, ckpts=(), hook=None, nb_pairs=16, nb_lg=32, lam=1.0, folds=range(5)):
    """P: dict XA,XB,t (A better prob). One fine-tuned model per D2 fold (that fold's LimeGS training split only).
    hook(step, models) called at steps in ckpts. Returns final models (list of nn.Module, eval mode)."""
    XA = torch.from_numpy(P["XA"]).to(dev)[:, None]; XB = torch.from_numpy(P["XB"]).to(dev)[:, None]; T = torch.from_numpy(P["t"]).float().to(dev); n = len(T)
    out = []; 
    for f in folds:
        tr = FOLDS[f][0]; XL = torch.from_numpy(S_LG[tr]).to(dev)[:, None]; YL = torch.from_numpy(Y_LG[tr]).to(dev); WL = torch.from_numpy(W_LG[tr]).to(dev)
        m = make(); m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt")); opt = torch.optim.AdamW(m.parameters(), lr)
        g = torch.Generator(device="cpu").manual_seed(1000 * seed + f); out.append(m)
        for st in range(1, steps + 1):
            m.train()
            ip = torch.randint(0, n, (nb_pairs,), generator=g).to(dev); il = torch.randint(0, len(tr), (nb_lg,), generator=g).to(dev)
            a, b, t = XA[ip], XB[ip], T[ip]
            sw = torch.rand(nb_pairs, generator=g).to(dev) < 0.5; a, b = torch.where(sw[:, None, None, None], b, a), torch.where(sw[:, None, None, None], XA[ip], b); t = torch.where(sw, 1 - t, t)
            k = int(torch.randint(0, 4, (1,), generator=g)); fl = bool(torch.randint(0, 2, (1,), generator=g))
            a, b = dihedral(a, k, fl), dihedral(b, k, fl)
            lo = m(torch.cat([a, b, aug_lg(XL[il])]))[:, 0]
            sa, sb, ll = lo[:nb_pairs], lo[nb_pairs:2 * nb_pairs], lo[2 * nb_pairs:]
            loss = F.binary_cross_entropy_with_logits(sa - sb, t) + lam * (F.binary_cross_entropy_with_logits(ll, YL[il], reduction="none") * WL[il]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if hook and st in ckpts: m.eval(); hook(st, f, m)
        m.eval()
    return out

def predict_pairs(ms, d):
    return logits_batch(ms, d["XA"]) - logits_batch(ms, d["XB"])   # sA - sB

def metrics(diff, d, rng=None, nboot=0):
    """diff = sA - sB. judge side: A preferred iff t>0.5. Returns dict."""
    ja = d["t"] > 0.5; sg = diff > 0; nz = diff != 0
    agree_j = float(np.mean(np.where(nz, sg == ja, 0.5)))
    tr = d["truth"]; ok = ~np.isnan(tr); agree_t = float(np.mean(np.where(nz[ok], sg[ok] == (tr[ok] > 0.5), 0.5))) if ok.any() else np.nan
    ordinal = np.where(d["t"] > 0.5, np.where(d["t"] > 0.9, 2, 1), np.where(d["t"] < 0.1, -2, -1))   # A-signed 4 levels
    tau = kendalltau(diff, ordinal)[0] if len(set(ordinal)) > 1 else np.nan
    if ja.any() and (~ja).any():
        pa, pb = diff[ja], diff[~ja]; auc = float(((pa[:, None] > pb[None]).mean() + 0.5 * (pa[:, None] == pb[None]).mean()))
    else: auc = np.nan
    r = dict(agree_judge=agree_j, agree_truth=agree_t, tau=float(tau), auroc=auc, n=len(diff), n_truth=int(ok.sum()))
    return r
def boot_ci(diff, d, key, nboot=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(diff); v = []
    for _ in range(nboot):
        i = rng.integers(0, n, n); v.append(metrics(diff[i], {k: d[k][i] for k in ("t", "truth")})[key])
    return np.nanpercentile(v, [2.5, 97.5])
