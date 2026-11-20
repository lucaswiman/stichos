"""Model inputs on the grid of the PHerc. 1447 refined labels (2026-11-20). The labels of windings w058 / w060 (YoussefMoNader/
ink-8um-pherc1447-surfaces, CC BY-NC 4.0, EVALUATION ONLY) are drawn on that dataset's own 24-layer render at 8.64 um, not on the
open-data render in data/pherc1447_w058. Stacks data/pherc1447_ymn_<w>/layers/00..23.tif -> sv_l0.npy [24, H, W], runs prep_unread.py
(ct96.npy at 9.6 um, 16 planes), and resamples the labels onto the ct96 grid: lab96.npy (share of each 9.6 um pixel labelled ink) and
mask96.npy (True where the whole pixel is inside the certainty mask).
usage: argus1447_labels_prep.py [w058 w060]"""
import sys, os, subprocess, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"
for w in (sys.argv[1:] or ["w058", "w060"]):
    D = f"{R}/data/pherc1447_ymn_{w}"; ls = [cv2.imread(f"{D}/layers/{i:02d}.tif", cv2.IMREAD_UNCHANGED) for i in range(24)]; assert all(l is not None and l.dtype == np.uint8 and l.ndim == 2 for l in ls)
    np.save(f"{D}/sv_l0.npy", np.stack(ls)); del ls
    subprocess.run([f"{R}/.venv/bin/python", "-I", f"{R}/code/unread/prep_unread.py", D, "8.64"], check=True)
    H, W = np.load(f"{D}/ct96.npy", mmap_mode="r").shape[:2]
    lab = cv2.imread(f"{R}/data/pherc1447_labels/{w}_inklabels.png", 0); msk = cv2.imread(f"{R}/data/pherc1447_labels/{w}_mask.png", 0); assert lab.shape == msk.shape == np.load(f"{D}/sv_l0.npy", mmap_mode="r").shape[1:]
    l96 = cv2.resize((lab > 127).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA); m96 = cv2.resize((msk > 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) >= 0.999
    np.save(f"{D}/lab96.npy", l96.astype(np.float16)); np.save(f"{D}/mask96.npy", m96)
    print(w, "ct96", (H, W), "| mask share %.3f" % m96.mean(), "| ink share of mask %.3f" % float((l96[m96] > 0.5).mean()), flush=True)
