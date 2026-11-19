"""AL-PUB v2 with the letter size normalised, as in homercomp_crops128.npz (window side = 1.5 x the letter's larger dimension).
AL-PUB crops are fixed 70 px squares around a clicked point, so letters fill anything from half to all of the crop. Here the ink of each crop
is thresholded, the component nearest the centre (among those covering at least 40 px) gives the letter's box, and a window 1.5 x its larger
side, centred on it, is resampled to 128 px (edge pixels repeated outside the crop). Crops where no such component is found, or whose box is
under 14 px or touches three or more borders, are dropped.
usage: prep_alpub2.py -> data/greek_htr/alpub_norm128.npz (X, Y, V vote fraction, M papyrus index, side = letter size found, in crop px)"""
import os, re, glob, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
R = "/home/lucaswiman/personal/scrollprize"; D = f"{R}/data/alpub_v2/datasets/miswindall/al-pub-v2/versions/1/ALPUB_v2/images"
NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho", "LunateSigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega"]
fs = sorted(glob.glob(f"{D}/*/*.jpg")); print(len(fs), "files")
def load(f):
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); inv = 255.0 - g.astype(np.float32); ink = np.clip(inv - cv2.GaussianBlur(inv, (0, 0), 8), 0, None); hi = np.quantile(ink, 0.995) + 1e-3; m = (ink / hi > 0.4).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3), np.uint8)), connectivity=8); best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 40: continue
        d = abs(cen[i][0] - 35) + abs(cen[i][1] - 35) - 0.02 * a
        if best is None or d < best[0]: best = (d, x, y, w, h)
    if best is None: return None
    _, x, y, w, h = best; side = max(w, h); touch = (x <= 0) + (y <= 0) + (x + w >= 70) + (y + h >= 70)
    if side < 14 or touch >= 3: return None
    cx, cy, s = x + w / 2, y + h / 2, side * 1.5; M_ = np.float32([[128 / s, 0, 64 - cx * 128 / s], [0, 128 / s, 64 - cy * 128 / s]])
    return cv2.warpAffine(g, M_, (128, 128), flags=cv2.INTER_CUBIC if s < 128 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE), side
with ThreadPoolExecutor(16) as ex: out = list(ex.map(load, fs, chunksize=512))
ok = np.array([o is not None for o in out]); X = np.stack([o[0] for o in out if o is not None]); side = np.array([o[1] for o in out if o is not None]); fs = [f for f, k in zip(fs, ok) if k]
Y = np.array([NAMES.index(f.split("/")[-2]) for f in fs]); vt = [os.path.basename(f).rsplit("_", 1)[1][:-4].split("-") for f in fs]; V = np.array([int(a) / max(int(b), 1) for a, b in vt], np.float32)
pid = [re.match(r"(.*?)_\d+_\d+_", os.path.basename(f)).group(1) for f in fs]; u = {p: i for i, p in enumerate(sorted(set(pid)))}; M = np.array([u[p] for p in pid])
np.savez(f"{R}/data/greek_htr/alpub_norm128.npz", X=X, Y=Y, V=V, M=M, side=side); print("kept", len(X), "of", len(ok), "| letter size in the 70 px crop, quantiles 10/50/90:", np.quantile(side, [0.1, 0.5, 0.9]), "| vote >= 0.7:", int((V >= 0.7).sum()))
