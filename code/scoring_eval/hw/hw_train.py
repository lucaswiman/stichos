"""Train one arm (see hw_model.ARMS) with the E2 recipe: 5-fold GroupKFold by panel, 40 epochs AdamW cosine, rot360/flip/zoom aug, BCE with label weights.
usage: hw_train.py ARM [epochs] [folds]   -> outputs/scoring_eval/HW/ARM/{fold*.pt, oof.npz, train.log}"""
import sys, os, json, time, numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hw_model as H
R = H.R; arm = sys.argv[1]; EP = int(sys.argv[2]) if len(sys.argv) > 2 else 40; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 5
O = f"{R}/outputs/scoring_eval/HW/{arm}"; os.makedirs(O, exist_ok=True); dev = torch.device("cuda"); cfg = H.ARMS[arm]
S = np.load(f"{R}/outputs/scoring_eval/E2/S192.npz")["S"]
rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); y = np.array([r["label"] == "positive" for r in rows])
w = np.array([r["weight"] for r in rows], np.float32); panel = np.array([r["panel_or_segment"] for r in rows])
def aug(x):
    B = x.shape[0]; th = torch.rand(B, device=dev) * 2 * np.pi; sc = 0.8 + 0.2 * torch.rand(B, device=dev)
    fl = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    c, s = torch.cos(th) * sc, torch.sin(th) * sc
    A = torch.stack([torch.stack([c * fl, -s, torch.zeros_like(c)], 1), torch.stack([s * fl, c, torch.zeros_like(c)], 1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False, padding_mode="zeros")
@torch.no_grad()
def predict(m, x):
    m.eval(); return np.concatenate([H.views_logit(m, torch.from_numpy(x[i:i + 64]).to(dev)[:, None]).cpu().numpy() for i in range(0, len(x), 64)])
oof = np.full(len(S), np.nan); t0 = time.time()
for f, (tr, te) in enumerate(GroupKFold(5).split(S, y, panel)):
    if f >= NF: break
    X, Y, W = (torch.from_numpy(a).to(dev) for a in (S[tr][:, None], y[tr].astype(np.float32), w[tr]))
    torch.manual_seed(f); m = H.Net(arm, f).to(dev)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], cfg["lr"]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP)
    for ep in range(EP):
        m.train(); perm = torch.randperm(len(X), device=dev); tot = 0
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]
            if len(b) < 2: continue
            lo = m(aug(X[b]))[:, 0]; loss = (F.binary_cross_entropy_with_logits(lo, Y[b], reduction="none") * W[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sch.step()
        if ep % 10 == 0 or ep == EP - 1: print(f"{arm} fold {f} ep {ep} loss {tot/len(X):.4f} {time.time()-t0:.0f}s", flush=True)
    oof[te] = predict(m, S[te])
    print(f"{arm} fold {f} AUROC {roc_auc_score(y[te], oof[te]) if len(set(y[te])) > 1 else float('nan'):.3f}", flush=True)
    torch.save(m.state_dict(), f"{O}/fold{f}.pt")
np.savez(f"{O}/oof.npz", oof=oof, y=y, panel=panel)
ok = np.isfinite(oof); print(f"{arm} OOF AUROC {roc_auc_score(y[ok], oof[ok]):.4f} n={ok.sum()} {time.time()-t0:.0f}s", flush=True)
