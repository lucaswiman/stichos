"""Second labelled test for the tracing result (2026-11-20): PHerc0841 segment 20260220213127-w00 (open data), a scroll none of argus-v3,
tequila, ink9um or LetterSeg trained on. sv_l0.npy = its native surface volume (9.366 um, 28 layers; fetch_segment.py). Runs prep_unread.py
(ct96.npy at 9.6 um) and puts the team's ink labels of 2026-09-18 (level 2 of the 2.4 um label grid = 9.61 um; inklabels / supervision,
zarr v3, read from data/pherc0841_w00/labels) onto the ct96 grid by index resampling (same mesh, same extent, as the argus authors do):
lab96.npy (ink), mask96.npy (supervised pixels: the area scored). EVALUATION ONLY.
usage: pherc0841_labels_prep.py"""
import subprocess, numpy as np, zarr
R = "/home/lucaswiman/personal/scrollprize"; D = f"{R}/data/pherc0841_w00"
subprocess.run([f"{R}/.venv/bin/python", "-I", f"{R}/code/unread/prep_unread.py", D, "9.366"], check=True)
H, W = np.load(f"{D}/ct96.npy", mmap_mode="r").shape[:2]; rd = lambda a: np.asarray(zarr.open_array(f"{D}/labels/{a}.zarr/2", mode="r")[:])
ink, sup, val = rd("inklabels"), rd("supervision"), rd("validation"); h0, w0 = ink.shape; yi = np.minimum((np.arange(H) * h0 / H).astype(int), h0 - 1); xi = np.minimum((np.arange(W) * w0 / W).astype(int), w0 - 1)
print("label grid", ink.shape, "values ink", np.unique(ink)[:6], "sup", np.unique(sup)[:6], "val", np.unique(val)[:6], "| supervised share %.3f, ink share of supervised %.3f, validation share %.3f" % ((sup > 0).mean(), (ink[sup > 0] > 0).mean(), (val > 0).mean()))
np.save(f"{D}/lab96.npy", (ink[yi][:, xi] > 0).astype(np.float16)); np.save(f"{D}/mask96.npy", sup[yi][:, xi] > 0); print("ct96", (H, W), "mask share %.3f" % (sup[yi][:, xi] > 0).mean())
