"""Further Scroll 1 regions for the adaptation experiments (segment 20230702185753; list in outputs/scorer_loss/more_regions.json), same
recipe as r2_make.py: 16 planes = means of 4 consecutive 2.4 um layers (22..85) clipped at 200, 4x4 in-plane mean -> 9.6 um; hand labels and
supervision at 9.6 um; 'canon' = the official map of the region (the standard model), 3072 px.  usage: rn_make.py NAME
-> outputs/scorer_loss/pilot_NAME/{s1_ds4_16pl.npy, s1_ds4_lab.npz, canon.npy, pub.npy (copy of canon; only used for an unused metric)}"""
import sys, json, numpy as np, zarr, time, glob, os, cv2, tifffile
R = "/home/lucaswiman/personal/scrollprize"; name = sys.argv[1]; r = [x for x in json.load(open(f"{R}/outputs/scorer_loss/more_regions.json")) if x["name"] == name][0]; Y0, X0, N = r["y0"], r["x0"], 12288
O = f"{R}/outputs/scorer_loss/pilot_{name}"; os.makedirs(O, exist_ok=True)
v = np.load(f"{R}/data/crop_20230702185753_{name}/vol_y{Y0}_x{X0}_{N}.npy", mmap_mode="r"); Z, H, W = v.shape; t0 = time.time(); print(name, v.shape, "nonzero share of layer 50:", float((np.asarray(v[50, ::16, ::16]) > 0).mean()), flush=True)
out = np.zeros((H // 4, W // 4, 16), np.uint8)
for j in range(16):
    acc = np.zeros((H // 4, W // 4), np.float32)
    for l in range(22 + 4 * j, 26 + 4 * j): acc += np.minimum(np.asarray(v[l]), 200).astype(np.float32).reshape(H // 4, 4, W // 4, 4).mean((1, 3))
    out[:, :, j] = np.round(acc / 4).astype(np.uint8)
np.save(f"{O}/s1_ds4_16pl.npy", out)
lab = zarr.open_group(f"{R}/data/T1_labels/inklabels.zarr", mode="r")["0"][Y0:Y0 + N, X0:X0 + N] > 127; sup = zarr.open_group(f"{R}/data/T1_labels/supervision.zarr", mode="r")["0"][Y0:Y0 + N, X0:X0 + N] > 127
l4 = lab.reshape(N // 4, 4, N // 4, 4).mean((1, 3)); s4 = sup.reshape(N // 4, 4, N // 4, 4).mean((1, 3)); ink, sp = l4 > 0.5, s4 == 1.0
np.savez_compressed(f"{O}/s1_ds4_lab.npz", ink=ink, sup=sp); print(name, "labelled share left/right half", sp[:, :1536].mean().round(3), sp[:, 1536:].mean().round(3))
off = tifffile.imread(glob.glob(f"{R}/data/official_pred_20230702185753/*.tif")[0])[Y0:Y0 + N, X0:X0 + N]; c = cv2.resize(off, (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
np.save(f"{O}/canon.npy", c.astype(np.float16)); np.save(f"{O}/pub.npy", c.astype(np.float16)); print(name, "done", round(time.time() - t0), flush=True)
