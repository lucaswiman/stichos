"""Ink-map-like frames from real papyrus pages (HomerComp), generated on GPU, with letter positions and classes kept.
Shared training source for the letter-centred scorer ideas. Degradation ops are adapted from code/greek_htr/train.py::degrade
(the suite the letter classifier was trained with), rescaled from 128 px glyph crops (letter ~85 px) to frames (letter ~64 px).

  pg = Pages(dev, "tr")                       # or "va" (held-out manuscripts, same split as the letter classifier)
  b = pg.sample(B, out=192, L=level, rot=180, mirror=True)
     b["P"]     [B,1,out,out] degraded ink-map-like frame in [0,1] (plays the role of an ink model's probability map)
     b["clean"] [B,1,out,out] the same frame's clean thick-stroke ink mask (what a perfect ink model would give)
     b["let"]   [B,maxL,5]    (cx, cy, w, h, class) in output pixels; class -1 = padding / outside the frame / mirrored sample
     b["L"]     [B]           degradation level used (0 = clean ... 1.3 = heavy; > 1 also turns strokes into blobs)
  soft_rank(P)                                # the scorer's input representation (rank_maps_eq soft map), on GPU
"""
import math, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"; C = 320
def gk(sigma, dev):
    r = max(1, int(math.ceil(3 * sigma))); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32); k = torch.exp(-x ** 2 / (2 * sigma ** 2)); return k / k.sum()
def blur(x, sigma):
    if not torch.is_tensor(sigma):
        if sigma < 0.3: return x
        k = gk(sigma, x.device); r = (len(k) - 1) // 2
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1)); return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    out = torch.empty_like(x); q = torch.round(sigma * 2) / 2
    for s in torch.unique(q):
        m = q == s; out[m] = blur(x[m], float(s))
    return out
def smooth_noise(B, size, cell, dev):
    lo = torch.randn(B, 1, max(2, size // cell), max(2, size // cell), device=dev); n = F.interpolate(lo, size=(size, size), mode="bicubic", align_corners=False)
    n = n - n.mean((2, 3), keepdim=True); return n / (n.std((2, 3), keepdim=True) + 1e-6)
def thresh_frac(n, frac):
    B = n.shape[0]; flat = n.view(B, -1); s, _ = flat.sort(dim=1); idx = ((1 - frac).clamp(0, 0.9999) * (flat.shape[1] - 1)).long()
    return (n > s.gather(1, idx.view(-1, 1)).view(B, 1, 1, 1)).float()
def dilate(x, ks):
    out = x.clone()
    for k in torch.unique(ks):
        m = ks == k; kk = int(k)
        if kk > 1: out[m] = F.max_pool2d(x[m], kk, 1, kk // 2)
    return out
@torch.autocast("cuda", enabled=False)
def soft_rank(P, M=None):
    """GPU copy of e1_core.rank_maps_eq's soft map S: 0 below the top-28% value, 1 above the top-5% value, linear in between
    (ranks counted among valid pixels; thresholds capped at the number of pixels above the frame minimum)."""
    B = P.shape[0]; v = P.reshape(B, -1).float(); m = torch.ones_like(v, dtype=torch.bool) if M is None else M.reshape(B, -1)
    vv = torch.where(m, v, torch.full_like(v, -1e9)); s, _ = vv.sort(dim=1, descending=True); n = m.sum(1)
    vmin = torch.where(m, v, torch.full_like(v, 1e9)).min(1).values; nfloor = ((v > vmin[:, None] + 1e-6) & m).sum(1)
    k28 = torch.minimum((0.28 * n).long(), nfloor); k05 = torch.minimum((0.05 * n).long(), nfloor)
    t28 = s.gather(1, (k28 - 1).clamp(min=0)[:, None]); t05 = s.gather(1, (k05.clamp(min=1) - 1)[:, None])
    S = ((v - t28) / (t05 - t28).clamp(min=1e-6)).clamp(0, 1) * (k28 >= 1)[:, None] * m
    return S.view_as(P)
class Pages:
    def __init__(self, dev, split="tr", realbg=True):
        z = np.load(f"{R}/data/greek_htr/pages_bank.npz"); self.dev = dev
        self.X = torch.from_numpy(z["X" + split]).to(dev); self.Lt = torch.from_numpy(z["L" + split]).to(dev); self.letters = [str(c) for c in z["letters"]]
        self.pool = None
        if realbg:
            pz = np.load(f"{R}/data/greek_htr/bg_pool.npz"); self.pool = [torch.from_numpy(pz[k]).to(dev) for k in pz.files]
    def U(self, B, a, b): return torch.rand(B, device=self.dev) * (b - a) + a
    def pool_crop(self, out):
        a = self.pool[np.random.randint(len(self.pool))]; H, W = a.shape; lo = min(H, W, int(out * 0.94)); hi = min(H, W, int(out * 2.0)); side = np.random.randint(lo, hi + 1)
        y, x = np.random.randint(0, H - side + 1), np.random.randint(0, W - side + 1); c = F.interpolate(a[y:y + side, x:x + side][None, None], size=(out, out), mode="bilinear", align_corners=False)[0, 0]
        if np.random.rand() < 0.5: c = c.flip(1)
        if np.random.rand() < 0.5: c = c.flip(0)
        return c
    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)      # safe to call from inside an autocast block
    def sample(self, B, out=192, L=None, rot=180.0, mirror=True, zoom=(0.8, 1.25), idx=None, realbg_p=0.8):
        dev, U = self.dev, self.U
        idx = torch.randint(0, len(self.X), (B,), device=dev) if idx is None else idx
        L = U(B, 0, 1.3) if L is None else (torch.full((B,), float(L), device=dev) if not torch.is_tensor(L) else L.to(dev).float())
        g = self.X[idx].float().unsqueeze(1) / 255; inv = 1 - g; ink = (inv - blur(inv, 11.0)).clamp(min=0); let0 = self.Lt[idx]; val0 = let0[..., 4] >= 0
        # keep ink only inside (slightly enlarged) annotated letter boxes: removes papyrus texture, holes and photo background
        ar = torch.arange(C, device=dev, dtype=torch.float32)
        xm = ((ar[None, None] - let0[..., 0:1]).abs() <= let0[..., 2:3] * 0.6 + 2) & val0[..., None]; ym = ((ar[None, None] - let0[..., 1:2]).abs() <= let0[..., 3:4] * 0.6 + 2) & val0[..., None]
        box = (torch.bmm(ym.float().transpose(1, 2), xm.float()) > 0).float().unsqueeze(1); ink = ink * blur(box, 1.5)
        hi = torch.quantile(ink.view(B, -1), 0.995, dim=1).view(-1, 1, 1, 1); ink = (ink / (hi + 1e-3)).clamp(0, 1)
        t = U(B, 0.25, 0.5).view(B, 1, 1, 1); tau = U(B, 0.03, 0.10).view(B, 1, 1, 1); m = torch.sigmoid((ink - t) / tau) * blur(box, 1.5)
        # geometry: rotation, zoom (normalised so the local median letter ink is ~64 px tall), optional mirror, window placed near a random letter, mild wobble
        sz = torch.where(val0, torch.maximum(let0[..., 2], let0[..., 3]), torch.full_like(let0[..., 2], float("nan"))); zl = (88.0 / torch.nanmedian(sz, dim=1).values).clamp(0.75, 3.0)   # boxes are ~1.5x the glyph ink: ink height ~64 px as in real frames
        th = U(B, -rot, rot) * math.pi / 180; z = U(B, *zoom); fl = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0) if mirror else torch.ones(B, device=dev)
        k = (out / C) / (z * zl); c, s = torch.cos(th) * k, torch.sin(th) * k
        j = torch.multinomial(val0.float() + 1e-6, 1)[:, 0]; lx = (let0[torch.arange(B), j, 0] + 0.5) / C * 2 - 1; ly = (let0[torch.arange(B), j, 1] + 0.5) / C * 2 - 1
        ox, oy = U(B, -0.5, 0.5), U(B, -0.5, 0.5); tx = lx - (c * fl * ox - s * oy); ty = ly - (s * fl * ox + c * oy)
        A = torch.stack([torch.stack([c * fl, -s, tx], 1), torch.stack([s * fl, c, ty], 1)], 1)
        grid = F.affine_grid(A, (B, 1, out, out), align_corners=False)
        amp = U(B, 0, 0.01 + 0.02 * L.clamp(max=1.3)).view(B, 1, 1, 1)
        disp = torch.cat([smooth_noise(B, out, 24, dev), smooth_noise(B, out, 24, dev)], 1).permute(0, 2, 3, 1) * amp
        m = F.grid_sample(m, grid + disp, mode="bilinear", padding_mode="zeros", align_corners=False)
        # letters -> output pixel coordinates
        let = let0.clone(); xin = (let[..., 0] + 0.5) / C * 2 - 1 - tx[:, None]; yin = (let[..., 1] + 0.5) / C * 2 - 1 - ty[:, None]
        det = (fl * k * k)[:, None]; xo = (c[:, None] * xin + s[:, None] * yin) / det; yo = (-s[:, None] * fl[:, None] * xin + c[:, None] * fl[:, None] * yin) / det
        let[..., 0] = ((xo + 1) * out - 1) / 2; let[..., 1] = ((yo + 1) * out - 1) / 2; let[..., 2] *= (z * zl)[:, None]; let[..., 3] *= (z * zl)[:, None]
        outside = (let[..., 0] < 0) | (let[..., 0] >= out) | (let[..., 1] < 0) | (let[..., 1] >= out); inside = ~outside & val0
        let[..., 4] = torch.where(outside | (fl[:, None] < 0), torch.full_like(let[..., 4], -1), let[..., 4])
        # thick, smooth, rounded strokes, as ink predictions have (blur then re-threshold; no square kernels)
        m = torch.sigmoid((blur(m, U(B, 2.5, 5.5)) - U(B, 0.14, 0.30).view(B, 1, 1, 1)) / 0.04); clean = m.clamp(0, 1)
        o = self.degrade(clean, L, realbg_p)
        return dict(P=o, clean=clean, let=let, inside=inside, L=L, idx=idx, mirrored=fl < 0)
    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    def degrade(self, clean, L, realbg_p=0.0):
        """Turn a clean stroke map [B,1,H,H] in [0,1] into an imperfect ink map at level L [B]: stroke holes, added blobs and speckle,
        blur, contrast loss, noise; above L ~ 0.8 strokes merge into saturated blobs. realbg_p > 0 also overlays crops of real
        other-scroll ink maps (NOTE: those are real blob maps; do not treat them as 'not handwriting' in a training target)."""
        dev, U = self.dev, self.U; B = clean.shape[0]; out = clean.shape[-1]
        Lv = L.clamp(max=1.3); Lb = Lv.view(B, 1, 1, 1)
        holes = thresh_frac(smooth_noise(B, out, int(np.random.choice([6, 10, 16])), dev), U(B, 0, 1) * (0.12 + 0.3 * Lv))
        m = clean * (1 - holes * (torch.rand(B, 1, 1, 1, device=dev) < 0.3 + 0.5 * Lb.clamp(max=1)).float())
        blobs = blur(thresh_frac(smooth_noise(B, out, int(np.random.choice([8, 12, 20])), dev), U(B, 0, 1) * (0.04 + 0.16 * Lv)), 1.5)
        speck = thresh_frac(smooth_noise(B, out, 3, dev), U(B, 0, 1) * (0.01 + 0.04 * Lv)); distract = torch.maximum(blobs, speck) * U(B, 0.5, 1).view(B, 1, 1, 1)
        o = blur(torch.maximum(m, distract), 0.5 + U(B, 0, 1) * (0.8 + 2.7 * Lv))
        lo = (U(B, 0, 1) * (0.08 + 0.15 * Lv)).view(B, 1, 1, 1); hi2 = (1 - U(B, 0, 1) * (0.35 + 0.2 * Lv.clamp(max=1))).view(B, 1, 1, 1)
        o = lo + (hi2 - lo) * o + smooth_noise(B, out, 8, dev) * (U(B, 0, 1) * (0.03 + 0.08 * Lv)).view(B, 1, 1, 1) + torch.randn_like(o) * (U(B, 0, 1) * (0.02 + 0.06 * Lv)).view(B, 1, 1, 1)
        o = o.clamp(0, 1)
        # blob regime (L > 0.8): strokes merge into saturated blobs, as in weak ink models
        pb = (L - 0.8).clamp(0, 1); do = torch.rand(B, device=dev) < pb
        if do.any():
            sg = 2 + 4 * (L[do] - 0.8).clamp(0, 1.2) * U(int(do.sum()), 0.5, 1); x = blur(o[do], sg); q = torch.quantile(x.view(x.shape[0], -1), 0.8, dim=1).view(-1, 1, 1, 1)
            o[do] = torch.sigmoid(U(int(do.sum()), 8, 20).view(-1, 1, 1, 1) * (x - q))
        if self.pool is not None and realbg_p > 0:
            bg = torch.stack([self.pool_crop(out) for _ in range(B)]).unsqueeze(1); a = (U(B, 0.4, 1.0) * (L / 0.8).clamp(0, 1)).view(B, 1, 1, 1) * (torch.rand(B, 1, 1, 1, device=dev) < realbg_p).float()   # real ink-map background, none at L = 0
            o = 1 - (1 - o) * (1 - a * bg)
        return o
