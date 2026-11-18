import sys, os, pickle, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from frames import *
import analyze as A
OUT = A.OUT
aw, vw, S0 = load_working(); side = side_px()
def zmin(r, which):
    eps = EPS[which]; out = []
    nl = {"B1": ["N3a", "N5a"], "B2": ["N4", "N5a"]}[which]; i = 0 if which == "B1" else 1
    for n in nl:
        d = r["nulls"][n][:, i]; med = np.median(d); mad = 1.4826 * np.median(np.abs(d - med)); out.append((r["real"][i] - med) / (mad + eps))
    return float(np.clip(min(out), -3, 10))
EPS = {"B1": 0.0246, "B2": 0.0080}  # eps_s from analyze.py (5% of p5-p95 range over the 73 real frames)
D = pickle.load(open(f"{OUT}/dense.pkl", "rb")); res = D["res"]; st = D["st"]
for r in res: r["z1"] = zmin(r, "B1"); r["z2"] = zmin(r, "B2"); r["hs"] = 0.5 * (r["z1"] + r["z2"])
shape = D["shape"]; gh = (shape[0] - side) // st + 1; gw = (shape[1] - side) // st + 1
def grid(key):
    g = np.full((gh, gw), np.nan)
    for r in res: g[r["y"] // st, r["x"] // st] = r[key]
    return g
# render each window's value at the frame centre cell (st x st) for display
def paint(g):
    img = np.full(shape, np.nan, np.float32)
    for (i, j), v in np.ndenumerate(g):
        if not np.isnan(v):
            y0 = i * st + side // 2 - st // 2; x0 = j * st + side // 2 - st // 2; img[y0:y0 + st, x0:x0 + st] = v
    return img
fig, ax = plt.subplots(1, 5, figsize=(22, 8.5))
ax[0].imshow(aw ** 0.7, cmap="gray"); ax[0].set_title("Scroll 1 ink prediction (working res)")
a1p = f"{OUT}/a1_table.pkl"
panels = [("z1", "B1 z_min (N3a,N5a)", 0, 8), ("z2", "B2 z_min (N4,N5a)", 0, 8), ("hs", "HS_B = mean(B1,B2 z_min)", 0, 8), ("ink", "ink fraction (P>0.5) [covariate]", 0, 0.35)]
for a, (k, t, lo, hi) in zip(ax[1:], panels):
    im = a.imshow(paint(grid(k)), cmap="viridis", vmin=lo, vmax=hi); a.set_title(t); plt.colorbar(im, ax=a, fraction=0.04)
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_segment_heatmaps.png", dpi=70); plt.close()
# A1 panel at the 73 half-stride frames if available
if os.path.exists(a1p):
    a1 = pickle.load(open(f"{OUT}/a1.pkl", "rb")); tb = pickle.load(open(a1p, "rb"))
    z = tb["z"]["N3a"]["_z"] if "_z" in tb["z"]["N3a"] else None
    img = np.full(aw.shape, np.nan, np.float32)
    for r, v in zip(a1, tb["real"]):
        f = r["frame"]; img[f["y"] + side // 4: f["y"] + 3 * side // 4, f["x"] + side // 4: f["x"] + 3 * side // 4] = v
    fig, ax = plt.subplots(1, 2, figsize=(11, 8.5)); ax[0].imshow(aw ** 0.7, cmap="gray"); im = ax[1].imshow(img, cmap="viridis", vmin=0.3, vmax=0.8)
    plt.colorbar(im, ax=ax[1], fraction=0.04); ax[1].set_title("A1 (max_theta T10), half-stride frames"); [a.set_xticks([]) for a in ax]; [a.set_yticks([]) for a in ax]
    plt.tight_layout(); plt.savefig(f"{OUT}/fig1b_A1_map.png", dpi=70); plt.close()
pickle.dump({(r["y"], r["x"]): (r["z1"], r["z2"], r["hs"]) for r in res}, open(f"{OUT}/dense_z.pkl", "wb"))
print("text-region vs margin means:", np.nanmean(grid("hs")))
