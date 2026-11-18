"""[hs_v2 copy of greek_htr/train.py + --hardneg: mirrored asymmetric letters, tile-shuffled glyphs and
letter fragments as explicit NOISE-class negatives; built BEFORE degradation so eval-time controls stay held-out.]
Train a Greek majuscule letter classifier on HomerComp papyrus glyphs, degraded on-GPU to look like
white-on-black ink-prediction maps. Scroll images are used for EVALUATION ONLY.

Variants (--variant):
  plain      : invert/binarize/thicken/blur, mild fixed noise
  curriculum : full degradation suite, strength ramps 0 -> 1.3 over training
  realbg     : curriculum + composited onto real ink-prediction background crops (other scrolls, no labels)
  physics    : soft ink mask -> PSF blur -> noisy signal -> sigmoid (detector-like), with curriculum
  shape      : curriculum, but model sees a binarized + distance-transform representation (train & test)
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision

P = "/home/lucaswiman/personal/scrollprize"
ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="plain")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--arch", default="resnet18")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
ap.add_argument("--rot", type=float, default=45)
ap.add_argument("--center", type=int, default=0)
ap.add_argument("--hn_probs", default="0.45,0.35,0.20")  # mirror, shuffle, fragment
ap.add_argument("--hardneg", type=float, default=0.0)  # fraction of batch that is hard negatives
ap.add_argument("--flipaug", type=float, default=0.0)  # prob. of mirroring a letter glyph WITH ITS LABEL KEPT (mirror-invariant reading)
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = "cuda"
OUT = args.out or f"{P}/outputs/greek_htr/runs/{args.variant}"
os.makedirs(OUT, exist_ok=True)
S = 128
NOISE = 24  # class index for "not a letter"
NC = 25

d = np.load(f"{P}/data/greek_htr/homercomp_crops128.npz")
LETTERS = list(d["letters"]) + ["∅"]
Xtr = torch.from_numpy(d["Xtr"]).to(dev); Ytr = torch.from_numpy(d["Ytr"]).long().to(dev)
Btr = torch.from_numpy(d["Btr"]).to(dev)
Xva = torch.from_numpy(d["Xva"]).to(dev); Yva = torch.from_numpy(d["Yva"]).long().to(dev)
Bva = torch.from_numpy(d["Bva"]).to(dev)
pool = None
import sys; sys.path.insert(0, f"{P}/code/greek_htr")
if args.variant == "realbg":
    pz = np.load(f"{P}/data/greek_htr/bg_pool.npz")
    pool = [torch.from_numpy(pz[k]).to(dev) for k in pz.files]

# ---------------------------------------------------------------- GPU degradation ops
def gk(sigma):
    r = max(1, int(math.ceil(3 * sigma))); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); return k / k.sum()

def blur(x, sigma):
    """x (B,1,H,W); sigma float or (B,) tensor -> chunks by rounded sigma."""
    if not torch.is_tensor(sigma):
        if sigma < 0.3: return x
        k = gk(sigma); r = (len(k) - 1) // 2
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    out = torch.empty_like(x); q = torch.round(sigma * 2) / 2
    for s in torch.unique(q):
        m = q == s; out[m] = blur(x[m], float(s))
    return out

def smooth_noise(B, cell):
    lo = torch.randn(B, 1, max(2, S // cell), max(2, S // cell), device=dev)
    n = F.interpolate(lo, size=(S, S), mode="bicubic", align_corners=False)
    n = n - n.mean((2, 3), keepdim=True); return n / (n.std((2, 3), keepdim=True) + 1e-6)

def thresh_frac(n, frac):
    """binary mask with ~frac of pixels set, per sample (frac (B,))."""
    B = n.shape[0]; flat = n.view(B, -1)
    s, _ = flat.sort(dim=1); idx = ((1 - frac).clamp(0, 0.9999) * (flat.shape[1] - 1)).long()
    t = s.gather(1, idx.view(-1, 1)).view(B, 1, 1, 1)
    return (n > t).float()

def U(B, a, b): return torch.rand(B, device=dev) * (b - a) + a

def ink_from_gray(g):
    """papyrus gray uint8 (B,H,W) -> ink map in [0,1], ink high."""
    x = g.float().unsqueeze(1) / 255
    inv = 1 - x
    bg = blur(inv, 14.0)
    ink = (inv - bg).clamp(min=0)
    hi = torch.quantile(ink.view(ink.shape[0], -1), 0.995, dim=1).view(-1, 1, 1, 1)
    return (ink / (hi + 1e-3)).clamp(0, 1)

def geom(x, L, train=True):
    B = x.shape[0]
    ang = U(B, -args.rot, args.rot) * math.pi / 180; sc = U(B, 0.85, 1.18); sh = U(B, -0.2, 0.2)
    tx, ty = U(B, -0.07, 0.07), U(B, -0.07, 0.07)
    c, s = torch.cos(ang), torch.sin(ang)
    A = torch.stack([torch.stack([c / sc, (-s + sh) / sc, tx], 1), torch.stack([s / sc, c / sc, ty], 1)], 1)
    grid = F.affine_grid(A, x.shape, align_corners=False)
    amp = U(B, 0, 0.02 + 0.04 * L).view(B, 1, 1, 1)
    disp = torch.cat([smooth_noise(B, 16), smooth_noise(B, 16)], 1).permute(0, 2, 3, 1) * amp.view(B, 1, 1, 1)
    return F.grid_sample(x, grid + disp, mode="bilinear", padding_mode="zeros", align_corners=False)

def dilate(x, ks):
    out = x.clone()
    for k in torch.unique(ks):
        m = ks == k; kk = int(k)
        if kk > 1: out[m] = F.max_pool2d(x[m], kk, 1, kk // 2)
    return out

def erode(x, ks):
    return 1 - dilate(1 - x, ks)

def degrade(g, L, variant, is_noise):
    """g uint8 (B,H,W) papyrus crops; L curriculum level (float, >=0). returns (B,1,S,S) in [0,1]."""
    B = g.shape[0]
    ink = ink_from_gray(g)
    # random binarization threshold (soft)
    t = U(B, 0.25, 0.6).view(B, 1, 1, 1); tau = U(B, 0.02, 0.12).view(B, 1, 1, 1)
    m = torch.sigmoid((ink - t) / tau)
    m = geom(m, L)
    # thicken: ink predictions have fat strokes
    ks = torch.randint(0, 5, (B,), device=dev) * 2 + 1  # 1..9
    ks = torch.where(torch.rand(B, device=dev) < 0.7, ks.clamp(min=5), ks)
    m = dilate(m, ks)
    m = erode(m, torch.where(torch.rand(B, device=dev) < 0.3, torch.full_like(ks, 3), torch.ones_like(ks)))
    if HN is not None and len(HN) == B and HN.any(): m = hard_neg_ops(m, HN)
    global LAST_CLEAN; LAST_CLEAN = m.clamp(0, 1)
    if variant == "plain":
        Lv = 0.3
    else:
        Lv = L
    # stroke breaks / dropout
    holes = thresh_frac(smooth_noise(B, int(np.random.choice([6, 10, 16]))), U(B, 0, 0.12 + 0.3 * Lv))
    m = m * (1 - holes * (torch.rand(B, 1, 1, 1, device=dev) < 0.3 + 0.5 * min(Lv, 1)).float())
    # partial occlusion
    occ = torch.rand(B, device=dev) < 0.25 * min(Lv, 1.3)
    if occ.any():
        x0 = torch.randint(0, S, (B,), device=dev); y0 = torch.randint(0, S, (B,), device=dev)
        w = torch.randint(S // 8, S // 3, (B,), device=dev); h = torch.randint(S // 8, S // 3, (B,), device=dev)
        yy, xx = torch.meshgrid(torch.arange(S, device=dev), torch.arange(S, device=dev), indexing="ij")
        box = ((xx[None] >= x0.view(-1, 1, 1)) & (xx[None] < (x0 + w).view(-1, 1, 1)) & (yy[None] >= y0.view(-1, 1, 1)) & (yy[None] < (y0 + h).view(-1, 1, 1)))
        m = m * (1 - (box & occ.view(-1, 1, 1)).float().unsqueeze(1))
    # blob distractors (teacher false positives: round-ish blobs, speckle)
    blobs = thresh_frac(smooth_noise(B, int(np.random.choice([8, 12, 20]))), U(B, 0.0, 0.04 + 0.16 * Lv))
    blobs = blur(blobs, 1.5)
    speck = thresh_frac(smooth_noise(B, 3), U(B, 0, 0.01 + 0.04 * Lv))
    distract = torch.maximum(blobs, speck) * U(B, 0.5, 1).view(B, 1, 1, 1)
    if variant == "physics":
        psf = U(B, 1.5, 3 + 3 * Lv)
        sig = blur(torch.maximum(m, distract * 0.9), psf)
        sig = sig * U(B, 0.6, 1.3).view(B, 1, 1, 1) + smooth_noise(B, int(np.random.choice([4, 8, 16]))) * U(B, 0.02, 0.08 + 0.15 * Lv).view(B, 1, 1, 1) + torch.randn_like(sig) * U(B, 0, 0.05 + 0.1 * Lv).view(B, 1, 1, 1)
        k = U(B, 6, 16).view(B, 1, 1, 1); b = U(B, 0.25, 0.55).view(B, 1, 1, 1)
        out = torch.sigmoid(k * (sig - b))
        out = blur(out, U(B, 0.3, 1.5))
    else:
        out = torch.maximum(m, distract)
        out = blur(out, U(B, 0.5, 1.5 + 3.5 * Lv))
        lo = U(B, 0, 0.08 + 0.15 * Lv).view(B, 1, 1, 1); hi = U(B, 0.65 - 0.2 * min(Lv, 1), 1).view(B, 1, 1, 1)
        out = lo + (hi - lo) * out + smooth_noise(B, 8) * U(B, 0, 0.03 + 0.08 * Lv).view(B, 1, 1, 1) + torch.randn_like(out) * U(B, 0, 0.02 + 0.06 * Lv).view(B, 1, 1, 1)
    out = out.clamp(0, 1)
    if pool is not None:
        bg = torch.stack([pool_crop() for _ in range(B)]).unsqueeze(1)
        a = U(B, 0.4, 1.0).view(B, 1, 1, 1) * (torch.rand(B, 1, 1, 1, device=dev) < 0.8).float()
        out = 1 - (1 - out) * (1 - a * bg)
    return out

HN = None  # per-sample hard-negative kind: 0 none, 1 mirror (done on raw glyph), 2 tile-shuffle, 3 fragment
def hard_neg_ops(m, hn):
    m = m.clone(); B = m.shape[0]
    for i in torch.where(hn == 2)[0].tolist():
        T = int(np.random.choice([3, 4])); t = S // T; o = np.random.randint(0, t)
        r = torch.roll(m[i, 0], shifts=(-o, -o), dims=(0, 1))[:T * t, :T * t]
        tl = r.reshape(T, t, T, t).permute(0, 2, 1, 3).reshape(T * T, t, t)
        tl = tl[torch.randperm(T * T, device=dev)]
        if np.random.rand() < 0.5: tl = torch.stack([torch.rot90(x, int(np.random.randint(4))) for x in tl])
        new = torch.zeros_like(m[i, 0]); new[:T * t, :T * t] = tl.reshape(T, T, t, t).permute(0, 2, 1, 3).reshape(T * t, T * t)
        m[i, 0] = torch.roll(new, shifts=(o, o), dims=(0, 1))
    for i in torch.where(hn == 3)[0].tolist():
        # fragment: keep one random box covering ~15-35% of the area (a stroke or two), re-centred
        ys, xs = torch.where(m[i, 0] > 0.5)
        if len(ys) < 10: continue
        k = np.random.randint(len(ys)); cy, cx = int(ys[k]), int(xs[k])
        h, w = np.random.randint(int(0.3 * S), int(0.6 * S), 2)
        box = torch.zeros_like(m[i, 0]); box[max(0, cy - h // 2):cy + h // 2, max(0, cx - w // 2):cx + w // 2] = 1
        f = m[i, 0] * box
        m[i, 0] = torch.roll(f, shifts=(S // 2 - cy, S // 2 - cx), dims=(0, 1)) if np.random.rand() < 0.5 else f
    return m

def pool_crop():
    a = pool[np.random.randint(len(pool))]; H, W = a.shape
    side = np.random.randint(min(H, W, 120), min(H, W, 260) + 1) if min(H, W) > 120 else min(H, W)
    y, x = np.random.randint(0, H - side + 1), np.random.randint(0, W - side + 1)
    c = a[y:y + side, x:x + side][None, None]
    c = F.interpolate(c, size=(S, S), mode="bilinear", align_corners=False)[0, 0]
    if np.random.rand() < 0.5: c = c.flip(1)
    if np.random.rand() < 0.5: c = c.flip(0)
    return c

def to_shape(x):
    """shape-only representation: binarize at 0.5 after light blur, then distance transform (approx via iterated erosion)."""
    b = (blur(x, 1.0) > 0.45).float()
    acc = b.clone(); cur = b
    for _ in range(12):
        cur = 1 - F.max_pool2d(1 - cur, 3, 1, 1); acc = acc + cur
    return (acc / 13).clamp(0, 1) ** 0.5

_yy, _xx = torch.meshgrid(torch.arange(S, device=dev) - S / 2 + 0.5, torch.arange(S, device=dev) - S / 2 + 0.5, indexing="ij")
CENTER_W = (0.2 + 0.8 * torch.exp(-(_xx ** 2 + _yy ** 2) / (2 * (0.28 * S) ** 2))).view(1, 1, S, S)

unet = None
if args.variant == "denoise":
    import sys; sys.path.insert(0, f"{P}/code/greek_htr"); from unet import UNet
    unet = UNet(16).to(dev)

def prep(x):
    if unet is not None:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): x = torch.sigmoid(unet(x).float())
    if args.variant == "shape": x = to_shape(x)
    if args.center: x = x * CENTER_W
    x = x.repeat(1, 3, 1, 1)
    return (x - 0.45) / 0.25

# ---------------------------------------------------------------- model
if args.arch == "resnet18":
    model = torchvision.models.resnet18(weights="IMAGENET1K_V1"); model.fc = nn.Linear(512, NC)
elif args.arch == "resnet34":
    model = torchvision.models.resnet34(weights="IMAGENET1K_V1"); model.fc = nn.Linear(512, NC)
elif args.arch == "convnext_tiny":
    model = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1"); model.classifier[2] = nn.Linear(768, NC)
model = model.to(dev).to(memory_format=torch.channels_last)

# class-balanced-ish sampling: sqrt inverse frequency
cnt = torch.bincount(Ytr, minlength=24).float()
w = (1 / cnt.sqrt())[Ytr]; w = w / w.sum()
steps_per_epoch = len(Xtr) // args.bs
total = steps_per_epoch * args.epochs
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
noise_frac = 0.12

ASYM = torch.tensor([LETTERS.index(c) for c in "ΡΕϹΝΚΓΒΖ"], device=dev)
ASYM_IDX = torch.where(torch.isin(Ytr, ASYM))[0]
def make_batch(step, X, Y, Bk, train=True, L=None):
    global HN
    nb = int(args.bs * noise_frac); nh = int(args.bs * args.hardneg) if train else 0; nl = args.bs - nb - nh
    idx = torch.multinomial(w, nl, replacement=True) if train else torch.randint(0, len(X), (nl,), device=dev)
    bi = torch.randint(0, len(Bk), (nb,), device=dev)
    gl = X[idx]
    if train and args.flipaug > 0:
        fl = torch.rand(nl, device=dev) < args.flipaug; gl = torch.where(fl.view(-1, 1, 1), gl.flip(2), gl)
    g = torch.cat([gl, Bk[bi]]); y = torch.cat([Y[idx], torch.full((nb,), NOISE, device=dev)])
    # half of noise samples: blank (pure distractor field)
    blank = torch.zeros(len(g), dtype=torch.bool, device=dev); blank[nl:] = torch.rand(nb, device=dev) < 0.5
    g = torch.where(blank.view(-1, 1, 1), torch.full_like(g, 200), g)
    HN = torch.zeros(len(g), dtype=torch.long, device=dev)
    if nh > 0:
        kind = torch.multinomial(torch.tensor([float(v) for v in args.hn_probs.split(",")], device=dev), nh, replacement=True) + 1
        hi = torch.where(kind == 1, ASYM_IDX[torch.randint(0, len(ASYM_IDX), (nh,), device=dev)], torch.randint(0, len(X), (nh,), device=dev))
        gh = X[hi]; gh = torch.where((kind == 1).view(-1, 1, 1), gh.flip(2), gh)
        g = torch.cat([g, gh]); y = torch.cat([y, torch.full((nh,), NOISE, device=dev)]); HN = torch.cat([HN, kind])
    if L is None:
        L = 1.3 * min(1.0, step / (0.7 * total)) if args.variant != "plain" else 0.3
        L = L * float(np.random.uniform(0.3, 1.0)) + 0.0  # mix levels within ramp
    x = degrade(g, L, "curriculum" if args.variant == "denoise" else args.variant, y == NOISE)
    return x, y

if os.environ.get("HN_PREVIEW"):
    from PIL import Image
    torch.manual_seed(1); np.random.seed(1)
    xs, ys = make_batch(int(0.8 * total), Xtr, Ytr, Btr)
    k = HN.cpu().numpy(); sel = np.r_[np.where(k == 1)[0][:16], np.where(k == 2)[0][:16], np.where(k == 3)[0][:16], np.where(k == 0)[0][:16]]
    sel = np.r_[sel, np.zeros(64 - len(sel), int)][:64]; print({j: int((k == j).sum()) for j in range(4)})
    sh = xs[sel, 0].cpu().numpy().reshape(8, 8, S, S).transpose(0, 2, 1, 3).reshape(8 * S, 8 * S)
    Image.fromarray((sh * 255).astype(np.uint8)).save(os.environ["HN_PREVIEW"]); raise SystemExit
log = open(f"{OUT}/log.txt", "w")
t0 = time.time(); step = 0
if unet is not None:
    # stage 1: train denoiser on synthetic (noisy -> clean glyph mask) pairs, curriculum to full strength
    uopt = torch.optim.AdamW(unet.parameters(), lr=2e-3, weight_decay=1e-4); unet.train(); NU = 600
    for us in range(NU):
        with torch.no_grad():
            x, y = make_batch(int(us / NU * total), Xtr, Ytr, Btr)
            tgt = (LAST_CLEAN * (y != NOISE).float().view(-1, 1, 1, 1))[:96]; x = x[:96]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = unet(x).float()
        l = F.binary_cross_entropy_with_logits(lo, tgt); uopt.zero_grad(); l.backward(); uopt.step()
        if us % 50 == 0: print(f"unet {us} bce {l.item():.3f} t {time.time()-t0:.0f}s", flush=True)
    unet.eval()
    torch.manual_seed(5); np.random.seed(5)
    with torch.no_grad():
        x, y = make_batch(int(0.8 * total), Xtr, Ytr, Btr); dn = torch.sigmoid(unet(x[:32]).float())
    from PIL import Image
    sh = torch.cat([x[:32, 0], dn[:, 0]], 1).cpu().numpy().reshape(4, 8, 2 * S, S).transpose(0, 2, 1, 3).reshape(8 * S, 8 * S)
    Image.fromarray((sh * 255).astype(np.uint8)).save(f"{OUT}/denoise_samples.png")
model.train()
for ep in range(args.epochs):
    for it in range(steps_per_epoch):
        with torch.no_grad():
            x, y = make_batch(step, Xtr, Ytr, Btr)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(prep(x).contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(out.float(), y, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); step += 1
        if step % 50 == 0:
            msg = f"ep {ep} step {step}/{total} loss {loss.item():.3f} t {time.time()-t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
    torch.save({"model": model.state_dict(), "arch": args.arch, "variant": args.variant, "letters": [str(l) for l in LETTERS], "args": vars(args), "unet": unet.state_dict() if unet is not None else None}, f"{OUT}/model.pt")
train_time = time.time() - t0

# ---------------------------------------------------------------- papyrus validation (held-out test manuscripts)
model.eval()
@torch.no_grad()
def predict(x, tta=False):
    if not tta:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return F.softmax(model(prep(x)).float(), 1)
    ps = []
    for ang in (-40, -20, 0, 20, 40):
        for sc in (0.9, 1.0, 1.1):
            a = math.radians(ang); A = torch.tensor([[math.cos(a) / sc, -math.sin(a) / sc, 0], [math.sin(a) / sc, math.cos(a) / sc, 0]], device=dev).expand(len(x), 2, 3)
            xx = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ps.append(F.softmax(model(prep(xx)).float(), 1))
    return torch.stack(ps).mean(0)

res = {"variant": args.variant, "arch": args.arch, "epochs": args.epochs, "train_time_s": round(train_time)}
g = torch.Generator(device=dev).manual_seed(123)
for name, L in [("val_clean", None), ("val_L0.5", 0.5), ("val_L1.0", 1.0)]:
    torch.manual_seed(123); np.random.seed(123)
    if L is None:
        x = ink_from_gray(Xva); x = dilate(torch.sigmoid((x - 0.4) / 0.06), torch.full((len(x),), 5, device=dev)); x = blur(x, 1.5)
    else:
        x = torch.cat([degrade(Xva[i:i + 512], L, args.variant if args.variant != "plain" else "curriculum", None) for i in range(0, len(Xva), 512)])
    p = torch.cat([predict(x[i:i + 512]) for i in range(0, len(x), 512)])
    res[name] = round((p.argmax(1) == Yva).float().mean().item(), 4)
    if name == "val_L1.0":
        sheet = x[:64, 0].cpu().numpy().reshape(8, 8, S, S).transpose(0, 2, 1, 3).reshape(8 * S, 8 * S)
        from PIL import Image
        Image.fromarray((sheet * 255).astype(np.uint8)).save(f"{OUT}/val_degraded_L1.png")
# training-like samples for visual check
torch.manual_seed(5); np.random.seed(5)
xs, ys = make_batch(int(0.8 * total), Xtr, Ytr, Btr)
from PIL import Image
sheet = xs[:64, 0].cpu().numpy().reshape(8, 8, S, S).transpose(0, 2, 1, 3).reshape(8 * S, 8 * S)
Image.fromarray((sheet * 255).astype(np.uint8)).save(f"{OUT}/train_samples.png")
open(f"{OUT}/train_samples_labels.txt", "w").write("".join(LETTERS[i] for i in ys[:64].tolist()))

# ---------------------------------------------------------------- REAL ink-prediction evaluation
import importlib.util, sys
sys.path.insert(0, f"{P}/code/greek_htr")
from real_eval import real_eval
HN = None
res.update(real_eval(predict, LETTERS, OUT, dev))
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, ensure_ascii=False))
