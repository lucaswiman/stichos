"""Pictures + agreement numbers for the three unread segments with the highest label-free letter score (2026-11-20).
Per segment: the published argus-v3 map (384 px tiles) aligned to our own maps from the same CT with 128 px tiles (argus128 = the same
weights with tiles smaller than a letter; tequila, ink9um = models that never trained on these scrolls; weak = our fragment-only model;
argus128_rev = depth order reversed, a control). Alignment offset found by correlation with argus128. For the two best non-overlapping
1 cm frames by published-argus contrast: a row of pictures. Also the stroke-level agreement (maps minus Gaussian sigma 40 px) of each of
our maps with the published argus map over all valid frames, with a 128 px shift as chance level.
usage: top_unread_pictures.py -> outputs/viz/top_unread/<segment>.png, outputs/scorer_loss/top_unread_agree.json"""
import os, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; OUTD = f"{R}/outputs/viz/top_unread"; os.makedirs(OUTD, exist_ok=True)
SEGS = {"pherc0211_lines123": ("PHerc0211_20261028201525", "PHerc. 211, segment crop1711-lines123 (9.4 um scan)"), "pherc0343_w047": ("PHerc0343_20261007213123", "PHerc. 343, segment w047-w048 (8.6 um scan)"), "pherc1447_0702": ("PHerc1447_20250702235910", "PHerc. 1447, segment 20250702235910 (8.6 um scan)")}
OURS = [("argus128", "argus-v3, 128 px tiles (ours)"), ("tequila", "tequila, 128 px tiles\n(never trained on this scroll)"), ("ink9um", "ink9um, 128 px tiles\n(never trained on this scroll)"), ("weak", "our weak model\n(fragments only)"), ("argus128_rev", "control: argus-v3, depth reversed")]
rank = json.load(open(f"{R}/outputs/scorer_loss/rank_models.json")); res = {}
def hp(M): return M - cv2.GaussianBlur(M, (0, 0), 40)
def cc(a, b): return float(np.corrcoef(a.ravel()[::3], b.ravel()[::3])[0, 1])
for seg, (pubkey, title) in SEGS.items():
    D = f"{R}/data/{seg}"; org = json.load(open(f"{D}/maps/crop.json"))["origin"]; maps = {n: np.load(f"{D}/maps/{n}.npy").astype(np.float32) for n, _ in OURS}; h, w = maps["argus128"].shape
    ct = np.load(f"{D}/ct96.npy", mmap_mode="r"); ctm = np.zeros((h, w), np.float32); sub = np.asarray(ct[org[0]:org[0] + h, org[1]:org[1] + w, 6:10]).astype(np.float32).mean(-1); ctm[:sub.shape[0], :sub.shape[1]] = sub; ne = ctm > 0
    pub = np.load(f"{R}/data/unread_preds/maps96/{pubkey}_argus.npy").astype(np.float32); a = cv2.GaussianBlur(maps["argus128"], (0, 0), 4); pb = cv2.GaussianBlur(pub, (0, 0), 4); best = (-2, 0, 0)
    for dy in range(-24, 49, 2):
        for dx in range(-24, 49, 2):
            y0, x0 = org[0] + dy, org[1] + dx
            if y0 < 0 or x0 < 0: continue
            hh, ww = min(h, pub.shape[0] - y0), min(w, pub.shape[1] - x0); c = float(np.corrcoef(a[:hh:4, :ww:4].ravel(), pb[y0:y0 + hh:4, x0:x0 + ww:4].ravel())[0, 1]); best = max(best, (c, dy, dx))
    c, dy, dx = best; y0, x0 = org[0] + dy, org[1] + dx; P = np.zeros((h, w), np.float32); hh, ww = min(h, pub.shape[0] - y0), min(w, pub.shape[1] - x0); P[:hh, :ww] = pub[y0:y0 + hh, x0:x0 + ww]
    frames = [(y, x) for y in range(0, h - 1023, 128) for x in range(0, w - 1023, 128) if ne[y:y + 1024, x:x + 1024].mean() >= 0.8]; HP = hp(P); out = dict(align_corr=c, align_dy=dy, align_dx=dx, frames=len(frames))
    for n, _ in OURS:
        Hn = hp(maps[n]); out[n] = dict(stroke_agreement=float(np.mean([cc(HP[y:y + 1024, x:x + 1024], Hn[y:y + 1024, x:x + 1024]) for y, x in frames])), shifted=float(np.mean([cc(HP[y:y + 1024, x:x + 1024], np.roll(Hn, 128, 1)[y:y + 1024, x:x + 1024]) for y, x in frames])))
    res[seg] = out; print(seg, f"alignment corr {c:.3f} at ({dy},{dx}) | stroke agreement with the published argus map: " + ", ".join(f"{n} {out[n]['stroke_agreement']:.3f} ({out[n]['shifted']:+.3f})" for n, _ in OURS), flush=True)
    # two best non-overlapping frames by the published argus map's contrast (rank_models.json frame positions are in published-map coordinates)
    cand = sorted([r for r in rank if r["seg"].replace(" ", "_").startswith(pubkey)], key=lambda r: -r["c_argus"]); top = []
    for r in cand:
        y, x = r["y"] - y0, r["x"] - x0
        if 0 <= y <= h - 1024 and 0 <= x <= w - 1024 and all(abs(y - t[0]) >= 768 or abs(x - t[1]) >= 768 for t in top): top.append((y, x, r["c_argus"]))
        if len(top) == 2: break
    lo, hi = np.percentile(ctm[ne], [1, 99]); ctn = np.clip((ctm - lo) / (hi - lo), 0, 1)
    panels = [(ctn, "raw CT (middle depth planes)"), (P, "published argus-v3, 384 px tiles")] + [(maps[n], lab) for n, lab in OURS]
    fig, ax = plt.subplots(len(top), len(panels), figsize=(3.3 * len(panels), 3.6 * len(top)), facecolor="white", squeeze=False)
    for i, (y, x, c_) in enumerate(top):
        for j, (im, lab) in enumerate(panels):
            ax[i, j].imshow(im[y:y + 1024, x:x + 1024], cmap="gray", vmin=0, vmax=1); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0: ax[i, j].set_title(lab, fontsize=9)
        ax[i, 0].set_ylabel(f"1 x 1 cm at (y {y}, x {x})\npublished-map letter score {c_:+.2f}", fontsize=8)
    fig.suptitle(f"{title}: the two frames with the highest label-free letter score", fontsize=12); fig.tight_layout(); fig.savefig(f"{OUTD}/{seg}.png", dpi=90); plt.close(fig)
json.dump(res, open(f"{R}/outputs/scorer_loss/top_unread_agree.json", "w"), indent=1); print("wrote", OUTD)
