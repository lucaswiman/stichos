"""Dense yardstick shared code. agreement(P, C, nonempty): per 512 px tile (4.9 mm), the correlation between a map P and the standard model's
map C of the same region, both blurred 0.1 mm. Tiles are used only where the CT is at least 95% non-empty and the standard map has at least 3%
ink (segment edges and blank margins are skipped). Returns dict(all=, left=, right=, tiles=[6x6 with NaN], n=valid tiles)."""
import numpy as np, cv2
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss"
def pilot(reg): return f"{S}/pilot" + ("" if reg in ("", "r1") else f"_{reg}")
def a2dir(reg): return f"{S}/A2" + ("" if reg in ("", "r1") else f"_{reg}")
def canon(reg):
    if reg in ("", "r1"): return cv2.resize(cv2.imread("/home/lucaswiman/personal/scrollprize/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return np.load(f"{pilot(reg)}/canon.npy").astype(np.float32)
def valid_tiles(C, ct=None):
    ne = np.ones((6, 6)) if ct is None else np.array([[float((np.asarray(ct[y:y + 512:8, x:x + 512:8]).max(-1) > 0).mean()) for x in range(0, 3072, 512)] for y in range(0, 3072, 512)])
    ink = np.array([[float((C[y:y + 512, x:x + 512] > 0.5).mean()) for x in range(0, 3072, 512)] for y in range(0, 3072, 512)]); return (ne >= 0.95) & (ink >= 0.03)
class Ref:
    def __init__(s, reg, sigma=10):
        s.C = canon(reg); s.Cb = cv2.GaussianBlur(s.C, (0, 0), sigma); s.sigma = sigma; s.V = valid_tiles(s.C, np.load(f"{pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r"))
    def __call__(s, P):
        Pb = cv2.GaussianBlur(P.astype(np.float32), (0, 0), s.sigma); t = np.full((6, 6), np.nan)
        for i in range(6):
            for j in range(6):
                if s.V[i, j]: t[i, j] = np.corrcoef(Pb[i * 512:(i + 1) * 512, j * 512:(j + 1) * 512].ravel()[::7], s.Cb[i * 512:(i + 1) * 512, j * 512:(j + 1) * 512].ravel()[::7])[0, 1]
        return dict(all=float(np.nanmean(t)), left=float(np.nanmean(t[:, :3])) if s.V[:, :3].any() else float("nan"), right=float(np.nanmean(t[:, 3:])) if s.V[:, 3:].any() else float("nan"), tiles=t, n=int(s.V.sum()))
