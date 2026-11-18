import sys, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages
R = "/home/lucaswiman/personal/scrollprize"; OUT = f"{R}/outputs/scoring_eval/HW/idea2"
class Det(nn.Module):
    def __init__(s, load=True):
        super().__init__(); m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(512, 25)
        if load: m.load_state_dict(torch.load(f"{R}/outputs/greek_htr/runs/C_realbg/model.pt", map_location="cpu", weights_only=False)["model"])
        s.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1); s.l2, s.l3, s.l4 = m.layer2, m.layer3, m.layer4
        s.r2, s.r3, s.r4 = nn.Conv2d(128, 128, 1), nn.Conv2d(256, 128, 1), nn.Conv2d(512, 128, 1)
        s.head = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 24, 1)); s.head[-1].bias.data.fill_(-2.19)
    def backbone_params(s): return [p for n in ("stem", "l2", "l3", "l4") for p in getattr(s, n).parameters()]
    def head_params(s): return [p for n in ("r2", "r3", "r4", "head") for p in getattr(s, n).parameters()]
    def forward(s, x):  # x: S in [0,1], B,1,192,192 -> logits B,24,24,24
        x = (x.repeat(1, 3, 1, 1) - 0.45) / 0.25; f2 = s.l2(s.stem(x)); f3 = s.l3(f2); f4 = s.l4(f3)
        up = lambda a: F.interpolate(a, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return s.head(F.relu(s.r2(f2) + up(s.r3(f3)) + up(s.r4(f4))))
def targets(let, G=24, st=8):
    B, N, _ = let.shape; dev = let.device; cls = let[..., 4].long(); ok = cls >= 0
    ci = (let[..., 0] / st).floor().clamp(0, G - 1); cj = (let[..., 1] / st).floor().clamp(0, G - 1)
    sig = (0.1 * torch.maximum(let[..., 2], let[..., 3]) / st).clamp(min=1.0)
    ar = torch.arange(G, device=dev, dtype=torch.float32)
    gx = torch.exp(-(ar[None, None] - ci[..., None]) ** 2 / (2 * sig[..., None] ** 2)); gy = torch.exp(-(ar[None, None] - cj[..., None]) ** 2 / (2 * sig[..., None] ** 2))
    g = gy[..., :, None] * gx[..., None, :] * ok[..., None, None]            # B,N,G,G
    T = torch.stack([(g * (cls == c)[..., None, None]).amax(1) for c in range(24)], 1)
    return T.clamp(max=1), ci, cj
def focal(logit, T):
    p = torch.sigmoid(logit.float()).clamp(1e-4, 1 - 1e-4); pos = (T >= 0.999).float(); npos = pos.sum().clamp(min=1)
    lp = -(1 - p) ** 2 * torch.log(p) * pos; ln = -((1 - T) ** 4) * p ** 2 * torch.log(1 - p) * (1 - pos)
    return (lp.sum() + ln.sum()) / npos
def bg_frames(pg, B, dev):
    bg = torch.stack([pg.pool_crop(192) for _ in range(B)]).unsqueeze(1); U = pg.U
    bl = pages.blur(pages.thresh_frac(pages.smooth_noise(B, 192, int(np.random.choice([8, 12, 20])), dev), U(B, 0.02, 0.25)), 1.5)
    sp = pages.thresh_frac(pages.smooth_noise(B, 192, 3, dev), U(B, 0.0, 0.05)); o = pages.blur(torch.maximum(bl, sp) * U(B, .5, 1).view(B, 1, 1, 1), 0.5 + U(B, 0, 2))
    a = U(B, 0.3, 1).view(B, 1, 1, 1); mode = (torch.rand(B, 1, 1, 1, device=dev) < 0.5).float()
    return (mode * o + (1 - mode) * a * bg).clamp(0, 1)
def batch(pg, B, dev, L=None, rot=45, bgfrac=0.1):
    b = pg.sample(B, 192, L=L if L is not None else pg.U(B, 0, 1.6), rot=rot, mirror=False); P, let = b["P"], b["let"].clone()
    if bgfrac > 0:
        m = torch.rand(B, device=dev) < bgfrac
        if m.any(): P = P.clone(); P[m] = bg_frames(pg, int(m.sum()), dev); let[m, :, 4] = -1
    return pages.soft_rank(P), let
def peaks(prob, thr):  # prob B,24,H,W -> list per item of (cls, i, j, conf) ; local maxima over 3x3 in same class
    mx = F.max_pool2d(prob, 3, 1, 1); keep = (prob == mx) & (prob >= thr); out = []
    for b in range(prob.shape[0]):
        c, i, j = keep[b].nonzero(as_tuple=True); out.append(torch.stack([c.float(), i.float(), j.float(), prob[b][c, i, j]], 1).cpu().numpy())
    return out
