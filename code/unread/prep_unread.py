"""Prepare a downloaded surface volume of an unread scroll for the ink models (2026-11-19).
Input: sv_l0.npy [L, H, W] uint8 (layers along the surface normal, all at the scan's voxel size PITCH um, middle layer = the sheet).
Output (same folder): ct96.npy [H', W', 16] uint8 at 9.6 um in-plane, 16 planes at 9.6 um spacing centred on the middle layer (as the
Scroll 1 preparation: 16 planes = 4-layer means of 2.4 um layers 22..85, i.e. +-72 um around the sheet), values clipped at 200 like it;
ct96_flip.npy the same with the depth order reversed; valid96.npy (non-empty mask); overview.png.
usage: prep_unread.py DIR PITCH_UM"""
import sys, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, pitch = sys.argv[1], float(sys.argv[2])
v = np.load(f"{D}/sv_l0.npy", mmap_mode="r"); L, H, W = v.shape; mid = (L - 1) / 2; s = pitch / 9.6
Ho, Wo = int(round(H * s)), int(round(W * s)); out = np.zeros((Ho, Wo, 16), np.uint8)
zs = mid + (np.arange(16) - 7.5) * 9.6 / pitch   # depth positions in layer units
assert zs.min() >= 0 and zs.max() <= L - 1, zs
for j, z in enumerate(zs):
    a = int(np.floor(z)); f = z - a; b = min(a + 1, L - 1)
    sl = (1 - f) * np.minimum(np.asarray(v[a]), 200).astype(np.float32) + f * np.minimum(np.asarray(v[b]), 200).astype(np.float32)
    out[:, :, j] = np.clip(np.round(cv2.resize(sl, (Wo, Ho), interpolation=cv2.INTER_AREA)), 0, 255).astype(np.uint8)
valid = cv2.resize((np.asarray(v[int(round(mid))]) > 0).astype(np.uint8), (Wo, Ho), interpolation=cv2.INTER_NEAREST) > 0
np.save(f"{D}/ct96.npy", out); np.save(f"{D}/ct96_flip.npy", np.ascontiguousarray(out[:, :, ::-1])); np.save(f"{D}/valid96.npy", valid)
print("in", v.shape, f"pitch {pitch} um -> out", out.shape, "| depth layers used %.2f..%.2f" % (zs.min(), zs.max()), "| non-empty share %.3f" % valid.mean())
plt.figure(figsize=(14, 14 * Ho / Wo)); plt.imshow(cv2.resize(out[:, :, 8], (Wo // 4, Ho // 4), interpolation=cv2.INTER_AREA), cmap="gray")
for y in range(0, Ho, 1024 // 4 * 4):
    plt.axhline(y / 4, color="r", lw=0.4)
for x in range(0, Wo, 1024 // 4 * 4):
    plt.axvline(x / 4, color="r", lw=0.4)
plt.title(f"{D}: plane 8 at 9.6 um (red grid = 1 cm)"); plt.tight_layout(); plt.savefig(f"{D}/overview.png", dpi=80)
