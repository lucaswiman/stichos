"""E1 helpers: transforms, fixed rank_maps (opt-in saturation cap), signal computation. hs_core imported read-only."""
import sys, numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/handwriting_score")
import hs_core
from hs_core import B1, B2, NULLS, QS
cv2.setNumThreads(1)
FLOOR = 0.05

def rank_maps_cap(Pf, M, seed=0, floor=FLOOR):
    """hs_core.rank_maps, but each q capped at the fraction of valid pixels with P > floor (no tie-jitter filling)."""
    rng = np.random.default_rng(seed)
    v = Pf[M] + rng.random(M.sum()).astype(np.float32) * 1e-6
    n = len(v); order = np.argsort(-v); nfloor = int((Pf[M] > floor).sum())
    out = {}
    def thr(q):
        k = min(int(q * n), nfloor)
        return np.inf if k < 1 else v[order[k - 1]]
    for q in QS:
        b = np.zeros(Pf.shape, bool); b[M] = v >= thr(q); out[q] = b
    t28, t05 = thr(0.28), thr(0.05)
    S = np.zeros(Pf.shape, np.float32)
    if np.isfinite(t28): S[M] = np.clip((v - t28) / max(t05 - t28, 1e-6), 0, 1)
    return out, S

def rank_maps_eq(Pf, M, floor=FLOOR):
    """cap (as rank_maps_cap) + deterministic, geometry- and monotone-equivariant tie-break: ties in P are ordered by the
    Gaussian-smoothed (sigma 1.5) average-rank of P, replacing hs_core's random raster-order jitter."""
    from scipy.stats import rankdata
    r = np.zeros(Pf.shape, np.float32); r[M] = rankdata(Pf[M], "average") / M.sum()
    w = ndi.gaussian_filter(M.astype(np.float32), 1.5); sm = ndi.gaussian_filter(r, 1.5) / np.maximum(w, 1e-6)
    v = Pf[M].astype(np.float64); tb = sm[M].astype(np.float64)
    order = np.lexsort((-tb, -v)); n = len(v)
    floor = v.min() + 1e-6          # monotone-invariant floor: only pixels tied with the minimum count as empty
    nfloor = int((v > floor).sum())
    rank = np.empty(n, np.int64); rank[order] = np.arange(n)        # 0 = highest
    out = {}
    for q in QS:
        k = min(int(q * n), nfloor); b = np.zeros(Pf.shape, bool); b[M] = rank < k; out[q] = b
    k28, k05 = min(int(.28 * n), nfloor), min(int(.05 * n), nfloor)
    S = np.zeros(Pf.shape, np.float32)
    if k28 >= 1:
        t28 = v[order[k28 - 1]]; t05 = v[order[max(k05, 1) - 1]]; S[M] = np.clip((v - t28) / max(t05 - t28, 1e-6), 0, 1)
    return out, S

import os
BLUR = float(os.environ.get("E1_BLUR", "0"))
def sig(Pf, M, do_b1, fix=0):
    if BLUR > 0: Pf = cv2.GaussianBlur(Pf.astype(np.float32), (0, 0), BLUR)
    Bs, S = {0: hs_core.rank_maps, 1: rank_maps_cap, 2: rank_maps_eq}[int(fix)](Pf, M)
    if do_b1: return float(B1(Bs, M)[0])
    return float(B2(Bs, M)["B2"])

def _rot17(img, interp):
    h, w = img.shape
    Mx = cv2.getRotationMatrix2D((w / 2, h / 2), 17, 1.0)
    return cv2.warpAffine(img, Mx, (w, h), flags=interp, borderValue=0)

def smooth_field(shape, rng, sigma=6):
    f = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma)
    return f / f.std()

def drop_components(P, M, frac, rng):
    """remove a fraction of the connected components of the top-28% (rank) map by setting them to 0."""
    B = hs_core.rank_maps(P, M)[0][0.28]
    lab, n = ndi.label(B)
    if n == 0: return P.copy()
    kill = rng.permutation(n)[: int(round(frac * n))] + 1
    out = P.copy(); out[np.isin(lab, kill)] = 0
    return out

GEOM = {
    "hflip": lambda a, nearest: a[:, ::-1], "vflip": lambda a, nearest: a[::-1], "rot90": lambda a, nearest: np.rot90(a),
    "rot180": lambda a, nearest: np.rot90(a, 2), "transpose": lambda a, nearest: a.T,
    "rot17": lambda a, nearest: _rot17(a.astype(np.float32), cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR),
}
def photo(name, P, M, rng, null=None):
    if name == "gamma0.5": return np.clip(P, 0, 1) ** 0.5
    if name == "gamma2": return np.clip(P, 0, 1) ** 2
    if name == "sigmoid12": return 1 / (1 + np.exp(-12 * (P - 0.5)))
    if name == "scale0.5": return P * 0.5
    if name == "unsharp": return P + 1.0 * (P - cv2.GaussianBlur(P, (0, 0), 2))
    if name == "hard0.5": return (P > 0.5).astype(np.float32)
    if name == "erode1": return cv2.erode(P, np.ones((3, 3), np.uint8))
    if name == "dilate1": return cv2.dilate(P, np.ones((3, 3), np.uint8))
    if name.startswith("alpha"):
        a = float(name[5:]); return np.maximum((1 - a) * P, a * null)
    if name.startswith("blur"): return cv2.GaussianBlur(P, (0, 0), float(name[4:]))
    if name.startswith("noise"): return P + float(name[5:]) * smooth_field(P.shape, rng)
    if name.startswith("drop"): return drop_components(P, M, float(name[4:]), rng)
    raise KeyError(name)

TRANSFORMS = ["identity"] + list(GEOM) + ["gamma0.5", "gamma2", "sigmoid12", "scale0.5", "unsharp", "hard0.5", "erode1", "dilate1"] + \
    [f"alpha{a}" for a in (0.25, 0.5, 0.75, 1)] + [f"blur{s}" for s in (3, 6, 13)] + [f"noise{a}" for a in (0.1, 0.2, 0.4)] + ["drop0.25", "drop0.5"]
ZSET = ["identity", "hflip", "gamma2", "hard0.5", "blur6", "alpha0.5"]

def apply(name, P, M, i, tag):
    """returns transformed (P, M) for frame i; deterministic per (i, name, tag)."""
    P = P.astype(np.float32)
    if name == "identity": return P, M
    if name in GEOM: return np.ascontiguousarray(GEOM[name](P, False)), np.ascontiguousarray(GEOM[name](M.astype(np.uint8), True)).astype(bool)
    rng = np.random.default_rng(5000 + i + (0 if tag == "n" else 7919))
    null = None
    if name.startswith("alpha"):
        null = NULLS["N5a"](P, M, np.random.default_rng(777 + i + (0 if tag == "n" else 7919)))
    return photo(name, P, M, rng, null).astype(np.float32), M
