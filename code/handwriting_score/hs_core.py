"""Handwriting-score core: frame cutting, rank binarisation, B1, B2, nulls N3a/N4/N5a."""
import numpy as np, cv2, torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.measure import regionprops, label

P = "/home/lucaswiman/personal/scrollprize"
H = 64                      # letter height at working resolution (px)
H_DS8 = 175.0               # measured letter height in official_ds8 px (19.2 um)  -> see measure_scale.py
PITCH_DS8_UM = 19.2
H_MM = H_DS8 * PITCH_DS8_UM / 1000          # 3.36 mm
WORK_UM = H_MM * 1000 / H                   # ~52.5 um
QS = (0.10, 0.18, 0.28)
CV = cv2
cv2.setNumThreads(1)

def side_px(area_cm2=4.0):
    return int(round(np.sqrt(area_cm2 * 100) * 1000 / WORK_UM))

def load_working():
    a = np.load(f"{P}/data/greek_htr/official_ds8.npy").astype(np.float32) / 255
    valid = ndi.binary_fill_holes(ndi.binary_closing(a > 0, np.ones((15, 15)), iterations=2))
    s = H / H_DS8
    h, w = int(round(a.shape[0] * s)), int(round(a.shape[1] * s))
    t = torch.from_numpy(a)[None, None]
    aw = F.interpolate(t, size=(h, w), mode="area")[0, 0].numpy()
    vw = F.interpolate(torch.from_numpy(valid.astype(np.float32))[None, None], size=(h, w), mode="area")[0, 0].numpy() > 0.99
    return aw, vw, s

# ---------------------------------------------------------------- binarisation
def rank_maps(Pf, M, seed=0):
    """returns dict q-> boolean B_q, soft S. rank-based, ties broken by a fixed tiny jitter. Invalid pixels excluded."""
    rng = np.random.default_rng(seed)
    v = Pf[M] + rng.random(M.sum()).astype(np.float32) * 1e-6
    out = {}
    order = np.argsort(-v)
    n = len(v)
    def thr(q): return v[order[max(0, int(q * n) - 1)]]
    for q in QS:
        t = thr(q); b = np.zeros(Pf.shape, bool); b[M] = v >= t; out[q] = b
    t28, t05 = thr(0.28), thr(0.05)
    S = np.zeros(Pf.shape, np.float32); S[M] = np.clip((v - t28) / max(t05 - t28, 1e-6), 0, 1)
    return out, S

# ---------------------------------------------------------------- B1
def _rot(img, ang, interp=cv2.INTER_LINEAR):
    h, w = img.shape
    Mx = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(img, Mx, (w, h), flags=interp, borderValue=0)

def _b_of_phi(Bf, Mf, phi):
    R = _rot(Bf, phi); Mr = _rot(Mf, phi) > 0.999
    cnt = Mr.sum(1); ok = cnt >= 0.5 * Bf.shape[1]
    if ok.sum() < 3 * H: return -1.0, 0
    r = np.where(ok, (R * Mr).sum(1) / np.maximum(cnt, 1), np.nan)
    # moving mean of length 4H over valid rows
    rv = np.where(ok, r, 0.0); wv = ok.astype(np.float64)
    k = np.ones(4 * H); num = np.convolve(rv, k, "same"); den = np.convolve(wv, k, "same")
    r = np.where(ok, r - num / np.maximum(den, 1), 0.0)
    n = len(r)
    full = np.fft.rfft(r, 2 * n); ac = np.fft.irfft(full * np.conj(full))[:n]
    wf = np.fft.rfft(wv, 2 * n); cn = np.fft.irfft(wf * np.conj(wf))[:n]   # pair counts
    ac = ac / max(ac[0], 1e-12)       # biased estimator (no pair-count rescale): unbiased one is noisy at long lags on ~3 lines
    lo, hi = int(1.4 * H), min(int(3.5 * H), n - 2)
    if hi <= lo: return -1.0, 0
    tau = lo + int(np.argmax(ac[lo:hi + 1]))
    return float(ac[tau] - ac[tau // 2]), tau

def B1(Bs, M):
    """Bs: dict q->bool maps. Returns (B1 median over q, phi*, tau*) ; median over q of each."""
    Mf = M.astype(np.float32); res = []
    for q, B in Bs.items():
        Bf = B.astype(np.float32)
        coarse = [(_b_of_phi(Bf, Mf, p)[0], p) for p in range(0, 180, 5)]
        b0, p0 = max(coarse)
        fine = [(_b_of_phi(Bf, Mf, p0 + d) + (p0 + d,)) for d in range(-4, 5)]
        b, tau, ph = max(fine)
        res.append((b, ph % 180, tau))
    res.sort()
    return res[1][0], res[1][1], res[1][2]

# ---------------------------------------------------------------- B2
def B2_one(B, M):
    Bc = B.copy()
    lab, n = ndi.label(Bc)
    if n == 0: return dict(B2=0, s1=0, s2=0, s3=0, wH=0)
    sizes = ndi.sum(Bc, lab, range(1, n + 1))
    keep = np.concatenate([[False], sizes >= max(1, (0.05 * H) ** 2)])
    Bc = keep[lab]
    A = Bc.sum()
    if A < 50: return dict(B2=0, s1=0, s2=0, s3=0, wH=0)
    sk = skeletonize(Bc)
    dt = ndi.distance_transform_edt(Bc)
    w = 2 * dt[sk]
    if len(w) < 10: return dict(B2=0, s1=0, s2=0, s3=0, wH=0)
    mw = np.median(w)
    s1 = float(np.clip(sk.sum() * mw / A, 0, 1))
    s2 = float(np.exp(-np.median(np.abs(w - mw)) / mw))
    sg = 0.1 * H
    I = ndi.gaussian_filter(Bc.astype(np.float32), sg)
    gx = ndi.sobel(I, 1) / 8; gy = ndi.sobel(I, 0) / 8
    Jxx = ndi.gaussian_filter(gx * gx, sg); Jyy = ndi.gaussian_filter(gy * gy, sg); Jxy = ndi.gaussian_filter(gx * gy, sg)
    jxx, jyy, jxy = Jxx[sk], Jyy[sk], Jxy[sk]
    tr = jxx + jyy; disc = np.sqrt(((jxx - jyy) / 2) ** 2 + jxy ** 2)
    coh = disc * 2 / np.maximum(tr, 1e-12)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy) % np.pi          # dominant gradient dir; mod pi
    hist = np.bincount(np.minimum((ang / np.pi * 12).astype(int), 11), weights=coh, minlength=12)
    p = hist / max(hist.sum(), 1e-12); p = p[p > 0]
    s3 = float(-(p * np.log(p)).sum() / np.log(12))
    return dict(B2=s1 * s2 * s3, s1=s1, s2=s2, s3=s3, wH=float(mw / H))

def B2(Bs, M):
    rs = [B2_one(B, M) for B in Bs.values()]
    out = {k: float(np.median([r[k] for r in rs])) for k in rs[0]}
    return out

# ---------------------------------------------------------------- nulls (all histogram-matched to the frame on valid pixels)
def _match_hist(x, Pf, M, rng):
    """rank-transfer the real frame's valid-pixel values onto null field x; invalid -> 0."""
    out = np.zeros_like(Pf)
    xv = x[M] + rng.random(M.sum()) * 1e-9
    vals = np.sort(Pf[M]); ranks = np.argsort(np.argsort(xv))
    out[M] = vals[ranks]
    return out

def null_N3a(Pf, M, rng):
    """permute H/2 tiles among fully-valid tiles (partially valid tiles stay put); M reapplied."""
    t = H // 2; h, w = Pf.shape; gh, gw = h // t, w // t
    pos = [(i, j) for i in range(gh) for j in range(gw) if M[i*t:(i+1)*t, j*t:(j+1)*t].all()]
    tiles = [Pf[i*t:(i+1)*t, j*t:(j+1)*t].copy() for i, j in pos]
    perm = rng.permutation(len(tiles)); out = Pf.copy()
    for (i, j), idx in zip(pos, perm): out[i*t:(i+1)*t, j*t:(j+1)*t] = tiles[idx]
    return out * M

def null_N4(Pf, M, rng, iters=10):
    fill = np.where(M, Pf, Pf[M].mean()).astype(np.float64)
    amp = np.abs(np.fft.rfft2(fill)); srt = np.sort(fill.ravel())
    x = rng.permutation(fill.ravel()).reshape(fill.shape)
    for _ in range(iters):
        f = np.fft.rfft2(x); x = np.fft.irfft2(amp * np.exp(1j * np.angle(f)), s=fill.shape)
        r = np.argsort(np.argsort(x.ravel())); x = srt[r].reshape(fill.shape)
    return (x * M).astype(np.float32)

def null_N5a(Pf, M, rng, bq=None):
    """matched elliptical blobs, uniform positions; area/aspect/orientation bootstrapped from components of B_0.18."""
    B = bq if bq is not None else rank_maps(Pf, M)[0][0.18]
    lab = label(B, connectivity=2)
    props = [p for p in regionprops(lab) if p.area >= (0.05 * H) ** 2 and p.axis_minor_length > 0.5]
    if len(props) == 0: return null_N4(Pf, M, rng)
    A = np.array([p.area for p in props]); maj = np.array([p.axis_major_length for p in props])
    mnr = np.array([p.axis_minor_length for p in props]); ori = np.array([p.orientation for p in props])
    target = B.sum() * rng.uniform(0.97, 1.03)
    h, w = Pf.shape; canvas = np.zeros((h, w), np.uint8)
    ys, xs = np.nonzero(M)
    # estimated blur of the frame = small; use 1.5 px
    done = 0; it = 0
    while done < target and it < 4000:
        i = rng.integers(len(props)); k = rng.integers(len(ys))
        asp = max(maj[i] / mnr[i], 1.0); bb = np.sqrt(A[i] / (np.pi * asp)); aa = bb * asp   # equal-AREA solid ellipse with the component's aspect
        cv2.ellipse(canvas, (int(xs[k]), int(ys[k])), (max(1, int(round(aa))), max(1, int(round(bb)))),
                    90 - np.degrees(ori[i]), 0, 360, 255, -1)
        it += 1
        if it % 8 == 0: done = (canvas[M] > 0).sum()
    # skimage orientation: angle between row axis and major axis (ccw); cv2 angle is clockwise from x-axis of the first axis.
    fld = cv2.GaussianBlur(canvas.astype(np.float32) / 255, (0, 0), 1.5)
    fld = fld + 1e-3 * ndi.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), 3)
    return _match_hist(fld, Pf, M, rng)

NULLS = {"N3a": null_N3a, "N4": null_N4, "N5a": null_N5a}
