import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from frames import *
import analyze as A
OUT = A.OUT; aw, vw, S0 = load_working()
def z(r, i, nl, eps):
    o = []
    for n in nl:
        d = np.array([x[("B1", "B2")[i]] for x in r["nulls"][n]]); med = np.median(d); o.append((r["real"][("B1", "B2")[i]] - med) / (1.4826 * np.median(np.abs(d - med)) + eps))
    return float(np.clip(min(o), -3, 10))
hs = np.array([0.5 * (z(r, 0, ["N3a", "N5a"], .0246) + z(r, 1, ["N4", "N5a"], .0080)) for r in A.T1])
print("HS_B vs rating spearman", A.spearmanr(hs, A.rating)[0], "vs weak", A.spearmanr(hs, A.weak)[0], "vs ink", A.spearmanr(hs, A.ink)[0])
np.save(f"{OUT}/hs_B_per_frame.npy", hs)
def frame(r):
    f = r["frame"]; y, x, s = f["y"], f["x"], f["side"]; return aw[y:y+s, x:x+s] * vw[y:y+s, x:x+s]
o = np.argsort(-hs); sel = list(o[:6]) + list(o[-6:])
fig, ax = plt.subplots(2, 6, figsize=(18, 6.4))
for a, i in zip(ax.ravel(), sel):
    a.imshow(frame(A.T1[i]), cmap="gray", vmin=0, vmax=.9); a.axis("off")
    a.set_title(f"f{i} HS_B={hs[i]:.1f} rate={A.rating[i]:.1f} ink={A.ink[i]:.2f}", fontsize=9)
fig.suptitle("Top 6 (row 1) and bottom 6 (row 2) frames by HS_B (B1,B2 only)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig2_top_bottom.png", dpi=60); plt.close()
# real vs null examples: best, median and a low frame
pick = [o[0], o[len(o) // 2], o[-1]]
fig, ax = plt.subplots(3, 4, figsize=(14, 10.5))
for row, i in zip(ax, pick):
    r = A.T1[i]; f = r["frame"]; y, x, s = f["y"], f["x"], f["side"]; Pf = frame(r); M = vw[y:y+s, x:x+s]; rng = np.random.default_rng(1)
    for a, (nm, img) in zip(row, [("real", Pf)] + [(n, NULLS[n](Pf, M, rng)) for n in ("N3a", "N4", "N5a")]):
        Bs, S = rank_maps(img, M); b1 = B1(Bs, M); b2 = B2(Bs, M)
        a.imshow(img, cmap="gray", vmin=0, vmax=.9); a.axis("off"); a.set_title(f"f{i} {nm}: B1={b1[0]:.2f} phi={b1[1]:.0f} B2={b2['B2']:.2f}", fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_real_vs_null.png", dpi=60); plt.close()
