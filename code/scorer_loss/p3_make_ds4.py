"""Pilot 3a: Scroll 1 crop at 9.6 um: 16 planes = means of 4 consecutive 2.4 um layers (22..85), in-plane 4x4 area mean.
-> outputs/scorer_loss/pilot/s1_ds4_16pl.npy uint8 [3072,3072,16]; labels/supervision at 9.6 um -> s1_ds4_lab.npz"""
import numpy as np, zarr, time
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scorer_loss/pilot"
v = np.load(f"{R}/data/crop_20230702185753_big/vol_y3584_x14336_12288.npy", mmap_mode="r"); Z, H, W = v.shape; t0 = time.time()
out = np.zeros((H // 4, W // 4, 16), np.uint8)
for j in range(16):
    acc = np.zeros((H // 4, W // 4), np.float32)
    for l in range(22 + 4 * j, 26 + 4 * j):
        a = np.minimum(np.asarray(v[l]), 200).astype(np.float32); acc += a.reshape(H // 4, 4, W // 4, 4).mean((1, 3))
    out[:, :, j] = np.round(acc / 4).astype(np.uint8); print(j, round(time.time() - t0), flush=True)
np.save(f"{O}/s1_ds4_16pl.npy", out)
Y0, X0, N = 3584, 14336, 12288
lab = zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr", mode="r")["0"][Y0:Y0 + N, X0:X0 + N] > 127
sup = zarr.open_group(f"{R}/data/T1_labels/supervision.zarr", mode="r")["0"][Y0:Y0 + N, X0:X0 + N] > 127
l4 = lab.reshape(N // 4, 4, N // 4, 4).mean((1, 3)); s4 = sup.reshape(N // 4, 4, N // 4, 4).mean((1, 3))
np.savez_compressed(f"{O}/s1_ds4_lab.npz", ink=(l4 > 0.5), sup=(s4 == 1.0)); print("sup frac", (s4 == 1).mean(), "ink of sup", (l4 > .5)[s4 == 1].mean())
