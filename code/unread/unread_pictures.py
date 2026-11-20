"""Pictures for an unread scroll (2026-11-19): raw CT vs weak model vs the label-free pipeline (and, as a reference only, an official automated
prediction from the open-data bucket). Sections u1f/u2f of PHerc1447 segment w062 (see pilot_u*/SOURCE.txt). Maps from unread_eval.py.
Zoomed crops: the centre of each section's LEFT half (the half the label-free runs trained on) and of its RIGHT half (never trained on);
fixed positions, not chosen by any model.
usage: [UNREAD_SECS=u1,u2] unread_pictures.py NAME:LABEL [NAME:LABEL ...]   (maps <section>_<NAME>.npy) -> outputs/viz/unread_pherc1447/"""
import sys, os, json, numpy as np, cv2, tifffile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; D = f"{R}/data/pherc1447_w062"; OUTD = f"{R}/outputs/viz/unread_pherc1447"; os.makedirs(OUTD, exist_ok=True)
MAPS = "/tmp/claude-1000/-home-lucaswiman-personal-scrollprize/a6958616-0678-4e14-9e73-9c0207e21910/scratchpad/unread_maps"
POS = {"u1": (512, 600), "u2": (512, 4000)}; SECS = {k: POS[k[:2]] for k in os.environ.get("UNREAD_SECS", "u1,u2").split(",")}   # u1f/u2f = reversed depth order
cols = [a.split(":", 1) for a in sys.argv[1:]]
off = cv2.resize(tifffile.imread(f"{D}/official_argus_v3.tif").astype(np.float32) / 255, (7884, 4284), interpolation=cv2.INTER_AREA)
for sec, (y0, x0) in SECS.items():
    ct = np.load(f"{R}/outputs/scorer_loss/pilot_{sec}/s1_ds4_16pl.npy"); ctm = ct[:, :, 6:10].astype(np.float32).mean(-1); ne = ct.max(-1) > 0
    lo, hi = np.percentile(ctm[ne], [1, 99]); ctn = np.clip((ctm - lo) / (hi - lo), 0, 1)
    res = json.load(open(f"{R}/outputs/scorer_loss/unread/{sec}.json"))
    panels = [(ctn, "raw CT (mean of the middle depth planes)")]
    for n, lab in cols: panels.append((np.load(f"{MAPS}/{sec}_{n}.npy").astype(np.float32), f"{lab}\narrangement contrast {res[n]['contrast']:+.3f}"))
    panels.append((off[y0:y0 + 3072, x0:x0 + 3072], "official automated prediction (argus-v3)\nreference only, not truth"))
    fig, ax = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.9), facecolor="white")
    for a_, (im, t) in zip(ax, panels):
        a_.imshow(cv2.resize(im, (768, 768), interpolation=cv2.INTER_AREA), cmap="gray", vmin=0, vmax=1); a_.set_title(t, fontsize=10); a_.set_xticks([]); a_.set_yticks([])
        a_.axvline(384, color="tab:orange", lw=0.8, ls="--")
    fig.suptitle(f"PHerc. 1447 (unread), segment w062, section {sec[:2]}: 3 x 3 cm. Label-free runs trained only on the LEFT half (dashed line)", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{OUTD}/section_{sec}.png", dpi=100); plt.close(fig)
    for side, (cy, cx) in (("left_trained", (1024, 256)), ("right_untouched", (1024, 1792))):
        sl = (slice(cy, cy + 1024), slice(cx, cx + 1024)); fig, ax = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 5.0), facecolor="white")
        for a_, (im, t) in zip(ax, panels):
            a_.imshow(im[sl], cmap="gray", vmin=0, vmax=1); a_.set_title(t.split("\n")[0], fontsize=10); a_.set_xticks([]); a_.set_yticks([])
        fig.suptitle(f"PHerc. 1447 section {sec[:2]}, 1 x 1 cm crop from the {side.replace('_', ' ')} half (fixed position)", fontsize=12)
        fig.tight_layout(); fig.savefig(f"{OUTD}/crop_{sec}_{side}.png", dpi=100); plt.close(fig)
print("wrote", OUTD)
