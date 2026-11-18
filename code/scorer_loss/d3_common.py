"""D3 scorer: shared definitions (band-quantile input transform, ResNet ensembles with 8-view logits, attacks)."""
import sys, json, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
R = "/home/lucaswiman/personal/scrollprize"; OUT = f"{R}/outputs/scorer_loss"; D3 = f"{OUT}/D3"
for p in ("code/scoring_eval", "code/handwriting_score", "code/scorer_loss"): sys.path.insert(0, f"{R}/{p}")
dev = torch.device("cuda")
cv2.setNumThreads(1)

def make_net(arch="resnet18"):
    m = getattr(torchvision.models, arch)(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(m.fc.in_features, 1); return m

def band_norm_b(P, M=None, lo=(.70, .74), hi=(.93, .97), leak=0.05):
    """P (B,H,W) -> S (B,H,W). Band-mean quantile thresholds with gradient; invalid pixels (M False) excluded and S=0."""
    B = P.shape[0]; Pf = P.reshape(B, -1)
    if M is None: nv = torch.full((B,), Pf.shape[1], device=P.device); Mf = None; Ps = Pf
    else: Mf = M.reshape(B, -1); nv = Mf.sum(1); Ps = torch.where(Mf, Pf, torch.full_like(Pf, -1e4))
    s, _ = torch.sort(Ps, dim=1); N = Pf.shape[1]; nin = N - nv; ar = torch.arange(N, device=P.device)[None]
    def band(a, b):
        i0 = (nin + (a * nv.float()).long())[:, None]; i1 = torch.maximum((nin + (b * nv.float()).long()), nin + (a * nv.float()).long() + 1)[:, None]
        w = ((ar >= i0) & (ar < i1)).float(); return (s.clamp(min=-1e3) * w).sum(1) / w.sum(1).clamp(min=1)
    t_lo, t_hi = band(*lo), band(*hi)
    z = (P - t_lo[:, None, None]) / (t_hi - t_lo).clamp(min=1e-6)[:, None, None]
    S = z.clamp(0, 1) + leak * (z - z.detach())
    if M is not None: S = S * M
    return S, t_lo, t_hi

def invalid_frames(P, M=None, lo=(.70, .74), hi=(.93, .97)):
    with torch.no_grad():
        _, tl, th = band_norm_b(P, M, lo, hi); f = (P > 0.5).float().flatten(1).mean(1) if M is None else ((P > 0.5) & M).float().flatten(1).sum(1) / M.flatten(1).sum(1).clamp(min=1)
        return ((th - tl) < 0.02) | (f > 0.6) | (f < 0.005)

def lowpass(x, sigma):
    if sigma <= 0: return x
    r = int(np.ceil(3 * sigma)); k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device).float() / sigma) ** 2); k = k / k.sum()
    x = F.pad(x, (r, r, r, r), mode="reflect")
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))

def views8(x):
    out = []
    for k in range(4):
        v = torch.rot90(x, k, (2, 3)); out += [v, v.flip(3)]
    return torch.cat(out)

class Ens:
    """members: list of nets. kind L: 192 px, bands .70-.74/.93-.97, lowpass 0.7. kind V: 160 px, bands .68-.72/.92-.96, no lowpass. D2: as L without lowpass."""
    def __init__(s, kind, models, size=None, lo=None, hi=None, sigma=None):
        s.kind, s.models = kind, models
        s.size = size or (160 if kind == "V" else 192); s.lo = lo or ((.68, .72) if kind == "V" else (.70, .74)); s.hi = hi or ((.92, .96) if kind == "V" else (.93, .97))
        import os; s.sigma = (float(os.environ.get("D3_SIGMA_L", open(f"{D3}/sigma_L.txt").read() if os.path.exists(f"{D3}/sigma_L.txt") else "0.7")) if kind == "L" else 0.0) if sigma is None else sigma
        for m in models:
            m.eval(); [p.requires_grad_(False) for p in m.parameters()]
    def prep(s, P, M=None):
        """P (B,H,W) any size -> pooled to s.size, band-normalised, lowpassed (B,1,s,s)."""
        if P.shape[-1] != s.size:
            rs = (lambda a: F.interpolate(a, size=(s.size, s.size), mode="bilinear", align_corners=False)) if P.shape[-1] < s.size else (lambda a: F.adaptive_avg_pool2d(a, s.size))
            P = rs(P[:, None])[:, 0]; M = None if M is None else (rs(M[:, None].float())[:, 0] > 0.5)
        S, _, _ = band_norm_b(P, M, s.lo, s.hi); return lowpass(S[:, None], s.sigma)
    def logits_S(s, x, member=None, aug_view=False):
        ms = s.models if member is None else [s.models[member]]
        return torch.stack([m(views8(x))[:, 0].view(8, -1).mean(0) for m in ms])    # (nm,B)
    def logits(s, P, M=None, bs=32):
        out = []
        for i in range(0, P.shape[0], bs):
            out.append(s.logits_S(s.prep(P[i:i + bs], None if M is None else M[i:i + bs])))
        return torch.cat(out, 1)
    def value(s, P, M=None):
        l = s.logits(P, M); return l.mean(0) - 0.5 * l.std(0, unbiased=False)
    def mean(s, P, M=None): return s.logits(P, M).mean(0)

def load_ens(kind, files):
    ms = []
    for f in files:
        m = make_net("resnet34" if kind == "V" else "resnet18"); m.load_state_dict(torch.load(f, map_location="cpu")); ms.append(m.to(dev))
    return Ens(kind, ms)

def load_d2(arm="a", folds=(0, 1, 2)):
    ms = []
    for f in folds:
        m = make_net(); m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_{arm}_fold{f}.pt")); ms.append(m.to(dev))
    return Ens("D2", ms)

def affine(x, th, sc, tx, ty, flip=None):
    """x (B,1,H,W); per-sample params tensors (B,)."""
    c, s_ = torch.cos(th) * sc, torch.sin(th) * sc; fl = torch.ones_like(c) if flip is None else flip
    A = torch.stack([torch.stack([c * fl, -s_, tx], 1), torch.stack([s_ * fl, c, ty], 1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False, padding_mode="reflection")

def rand_aff(B, rot=True, smin=0.85, smax=1.0, shift=0.08, g=None):
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, device=dev, generator=g)
    return dict(th=r(0, 2 * np.pi) if rot else torch.zeros(B, device=dev), sc=r(smin, smax), tx=r(-shift, shift), ty=r(-shift, shift))

# ---- data
def limegs():
    D = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz"); rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json"))
    return D["Pn"].astype(np.float32), D["Mn"], D["label"], rows

def to192(P, M=None):
    p = cv2.resize(P.astype(np.float32), (192, 192), interpolation=cv2.INTER_LINEAR)
    return p if M is None else (p, cv2.resize(M.astype(np.uint8), (192, 192), interpolation=cv2.INTER_NEAREST).astype(bool))

def logit_np(P): P = np.clip(P, .01, .99); return np.log(P / (1 - P))

# ---- attacks (batched, each item independent)
def attack(P0, obj, mode, steps, lr=0.1, cap=0.1, M=None, seed=0):
    """P0 (B,H,W) tensor in (0,1); obj(P)->(B,) to maximise. mode free|capped|eot. returns final P (B,H,W)."""
    g = torch.Generator(device=dev); g.manual_seed(seed)
    P0c = P0.clamp(.01, .99); th = torch.log(P0c / (1 - P0c)).clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=lr)
    for _ in range(steps):
        P = torch.sigmoid(th)
        if mode == "capped" or mode == "eot": P = P0 + (P - P0).clamp(-cap, cap)
        if mode == "eot":
            a = rand_aff(P.shape[0], g=g); Pa = affine(P[:, None], **a)[:, 0]
            with torch.autocast("cuda", dtype=torch.bfloat16): loss = -obj(Pa).float().sum()
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16): loss = -obj(P).float().sum()
        opt.zero_grad(); loss.backward(); opt.step()
    P = torch.sigmoid(th.detach())
    return (P0 + (P - P0).clamp(-cap, cap)) if mode in ("capped", "eot") else P

class PostNet(nn.Module):
    def __init__(s):
        super().__init__(); s.c1 = nn.Conv2d(1, 8, 5, padding=2); s.c2 = nn.Conv2d(8, 8, 5, padding=2); s.c3 = nn.Conv2d(8, 1, 5, padding=2)
        nn.init.zeros_(s.c3.weight); nn.init.zeros_(s.c3.bias)
    def forward(s, P):   # P (B,H,W) -> P'
        z = torch.log(P.clamp(.01, .99) / (1 - P.clamp(.01, .99)))[:, None]; h = F.relu(s.c1(z)); h = F.relu(s.c2(h)); return torch.sigmoid(z + s.c3(h))[:, 0]

def train_post(pool, obj, steps=200, bs=16, lr=3e-4, seed=0, every=10):
    """Adam on the residual net; keeps the iterate with the best objective on a fixed 32-frame subset of its own pool (the attacker's training data)."""
    g = torch.Generator(device="cpu"); g.manual_seed(seed); torch.manual_seed(seed); net = PostNet().to(dev); opt = torch.optim.Adam(net.parameters(), lr)
    best, bs_ = -1e9, {k: v.clone() for k, v in net.state_dict().items()}; chk = pool[:32]
    for step in range(steps):
        idx = torch.randperm(len(pool), generator=g)[:bs]; Pb = pool[idx.to(dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16): loss = -obj(net(Pb)).float().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % every == 0:
            with torch.no_grad(): sc = float(obj(net(chk)).mean())
            if sc > best: best, bs_ = sc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(bs_); return net
