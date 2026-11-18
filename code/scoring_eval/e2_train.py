"""E2 D2: ResNet-18 (1ch, random init) on soft rank maps. usage: e2_train.py ARM(a|b) OUT.npz [epochs] [folds]"""
import sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from sklearn.model_selection import GroupKFold
R = "/home/lucaswiman/personal/scrollprize"
arm, out = sys.argv[1], sys.argv[2]; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 40; NF = int(sys.argv[4]) if len(sys.argv) > 4 else 5
dev = torch.device("cuda")
Z = np.load(f"{R}/outputs/scoring_eval/E2/S192.npz"); S, neg, negsrc = Z["S"], Z["neg"], Z["negsrc"]
rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); y = np.array([r["label"] == "positive" for r in rows])
w = np.array([r["weight"] for r in rows], np.float32); panel = np.array([r["panel_or_segment"] for r in rows])
import os
YTRUE = y.copy()
if os.environ.get("E2_SHUF"):
    rg = np.random.default_rng(0)
    if os.environ["E2_SHUF"] == "across":   # T4: permute labels (and weights) across ALL windows, panel-agnostic
        pm = rg.permutation(len(y)); y[:] = y[pm]; w[:] = w[pm]
    else:
      for pn in set(panel):
        ii = np.where(panel == pn)[0]; y[ii] = y[rg.permutation(ii)]
    print("labels permuted within panel", (y != YTRUE).mean(), flush=True)
def make():
    m = torchvision.models.resnet18(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1); return m.to(dev)
def aug(x):
    B = x.shape[0]; th = torch.rand(B, device=dev) * 2 * np.pi; sc = 0.8 + 0.2 * torch.rand(B, device=dev)
    fl = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    c, s = torch.cos(th) * sc, torch.sin(th) * sc
    A = torch.stack([torch.stack([c * fl, -s, torch.zeros_like(c)], 1), torch.stack([s * fl, c, torch.zeros_like(c)], 1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False, padding_mode="zeros")
@torch.no_grad()
def predict(m, x):
    m.eval(); outs = []
    for i in range(0, len(x), 128):
        xb = torch.from_numpy(x[i:i + 128]).to(dev)[:, None]; l = 0
        for k in range(4):
            for f in (False, True):
                v = torch.rot90(xb, k, (2, 3)); v = v.flip(3) if f else v; l = l + m(v)[:, 0]
        outs.append((l / 8).cpu().numpy())
    return np.concatenate(outs)
oof = np.full(len(S), np.nan); t0 = time.time()
for f, (tr, te) in enumerate(GroupKFold(5).split(S, y, panel)):
    if f >= NF: break
    X = S[tr]; Y = y[tr].astype(np.float32); W = w[tr]
    if arm == "b":
        keep = np.isin(negsrc, tr); X = np.concatenate([X, neg[keep]]); Y = np.concatenate([Y, np.zeros(keep.sum(), np.float32)]); W = np.concatenate([W, np.ones(keep.sum(), np.float32)])
    X, Y, W = (torch.from_numpy(a).to(dev) for a in (X[:, None], Y, W))
    torch.manual_seed(f); m = make(); opt = torch.optim.AdamW(m.parameters(), 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP)
    for ep in range(EP):
        m.train(); perm = torch.randperm(len(X), device=dev); tot = 0
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]
            if len(b) < 2: continue
            lo = m(aug(X[b]))[:, 0]; loss = (F.binary_cross_entropy_with_logits(lo, Y[b], reduction="none") * W[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sch.step()
        if ep % 10 == 0 or ep == EP - 1: print(f"fold {f} ep {ep} loss {tot/len(X):.4f} {time.time()-t0:.0f}s", flush=True)
    oof[te] = predict(m, S[te])
    from sklearn.metrics import roc_auc_score
    print(f"fold {f} panels {sorted(set(panel[te]))[:3]}.. AUROC {roc_auc_score(y[te], oof[te]) if len(set(y[te]))>1 else float('nan'):.3f}", flush=True)
    torch.save(m.state_dict(), out.replace(".npz", f"_fold{f}.pt")); np.save(out.replace(".npz", f"_te{f}.npy"), te)
np.savez(out, oof=oof, y=y, ytrue=YTRUE)
