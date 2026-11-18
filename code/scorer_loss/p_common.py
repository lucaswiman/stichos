"""Pilot helpers for the scorer-as-loss spec (read-only reuse of scoring_eval code)."""
import sys, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/scoring_eval", "code/handwriting_score"): sys.path.insert(0, f"{R}/{p}")
import e1_core as E
dev = torch.device("cuda")
OUT = f"{R}/outputs/scorer_loss/pilot"

def make_d2():
    m = torchvision.models.resnet18(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1); return m

def load_d2(arm="a", folds=(0, 1, 2, 3, 4)):
    ms = []
    for f in folds:
        m = make_d2(); m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_{arm}_fold{f}.pt")); m = m.to(dev).eval()
        for p in m.parameters(): p.requires_grad_(False)
        ms.append(m)
    return ms

def soft_norm(P, leak=0.05, q_lo=0.72, q_hi=0.95):
    """Differentiable stand-in for rank_maps_eq's S: affine rescale between detached quantile thresholds, leaky clip."""
    v = P.detach().flatten(); t_lo = torch.quantile(v, q_lo); t_hi = torch.quantile(v, q_hi)
    z = (P - t_lo) / (t_hi - t_lo).clamp(min=1e-6)
    return z.clamp(0, 1) + leak * (z - z.detach())

def views(x):
    out = []
    for k in range(4):
        v = torch.rot90(x, k, (2, 3)); out += [v, v.flip(3)]
    return torch.cat(out)

def d2_logit(ms, S):
    """S (h,w) tensor in [0,1] -> mean logit over models x 8 views (differentiable)."""
    x = F.interpolate(S[None, None], size=(192, 192), mode="bilinear", align_corners=False)
    v = views(x); return torch.stack([m(v)[:, 0].mean() for m in ms]).mean()

def d2_hard(ms, Pn):
    """Reference non-differentiable path exactly as e3_d2.py: rank_maps_eq -> cv2 resize -> models."""
    S = E.rank_maps_eq(Pn.astype(np.float32), np.ones(Pn.shape, bool))[1]
    x = torch.from_numpy(cv2.resize(S, (192, 192), interpolation=cv2.INTER_LINEAR))[None, None].to(dev)
    with torch.no_grad(): v = views(x); return float(torch.stack([m(v)[:, 0].mean() for m in ms]).mean())
