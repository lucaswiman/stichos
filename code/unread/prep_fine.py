"""Prepare a 2.4 um surface volume's LEVEL-2 download (9.6 um in-plane, 109 layers at 2.4 um) for the ink models, exactly as the Scroll 1
preparation (p3_make_ds4.py): 16 planes = means of layers 22+4j .. 25+4j, values clipped at 200.
usage: prep_fine.py DIR   (DIR/sv_l2.npy [109, H, W]) -> DIR/ct96.npy [H, W, 16], valid96.npy, overview.png"""
import sys, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = sys.argv[1]; v = np.load(f"{D}/sv_l2.npy", mmap_mode="r"); L, H, W = v.shape; assert L == 109, v.shape; out = np.zeros((H, W, 16), np.uint8)
for j in range(16): out[:, :, j] = np.round(np.minimum(np.asarray(v[22 + 4 * j:26 + 4 * j]), 200).astype(np.float32).mean(0)).astype(np.uint8)
valid = np.asarray(v[54]) > 0; np.save(f"{D}/ct96.npy", out); np.save(f"{D}/valid96.npy", valid); print("out", out.shape, "non-empty share %.3f" % valid.mean())
plt.figure(figsize=(14, 14 * H / W)); plt.imshow(cv2.resize(out[:, :, 8], (W // 4, H // 4), interpolation=cv2.INTER_AREA), cmap="gray")
for y in range(0, H, 1024): plt.axhline(y / 4, color="r", lw=0.4)
for x in range(0, W, 1024): plt.axvline(x / 4, color="r", lw=0.4)
plt.title(f"{D}: plane 8 at 9.6 um (red grid = 1 cm)"); plt.tight_layout(); plt.savefig(f"{D}/overview.png", dpi=80)
