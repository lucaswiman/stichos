"""Picture of one rendered segment: CT plane and the ink maps written by unread_scan.py. usage: scan_picture.py SEGDIR OUT.png NAME[:LABEL] ..."""
import sys, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d, out = sys.argv[1], sys.argv[2]; cols = [a.split(":", 1) if ":" in a else [a, a] for a in sys.argv[3:]]
c = json.load(open(f"{d}/maps/crop.json")); y0, x0 = c["origin"]; h, w = c["shape"]; ct = np.load(f"{d}/ct96.npy", mmap_mode="r")
ctm = np.zeros((h, w), np.float32); src = np.asarray(ct[y0:y0 + h, x0:x0 + w, 6:10]).astype(np.float32).mean(-1); ctm[:src.shape[0], :src.shape[1]] = src; ne = ctm > 0
lo, hi = np.percentile(ctm[ne], [1, 99]); panels = [(np.clip((ctm - lo) / (hi - lo), 0, 1) * ne, "raw CT (middle depth planes)")] + [(np.load(f"{d}/maps/{n}.npy").astype(np.float32), lab) for n, lab in cols]
ys, xs = np.nonzero(ne); sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)); hh, ww = ys.max() + 1 - ys.min(), xs.max() + 1 - xs.min()
fig, ax = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6 * hh / ww + 0.6), facecolor="white")
for a_, (im, t) in zip(ax, panels):
    a_.imshow(im[sl], cmap="gray", vmin=0, vmax=1); a_.set_title(t, fontsize=11); a_.set_xticks([]); a_.set_yticks([])
fig.suptitle(f"{d.split('/')[-1]}: {hh * 0.0096:.1f} x {ww * 0.0096:.1f} mm", fontsize=12); fig.tight_layout(); fig.savefig(out, dpi=90)
