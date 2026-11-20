"""Is my preparation of the unread scroll's input the problem? (2026-11-20) The local official 9 um model (ink9um hybrid seed 42) is run on a
native 8.64 um crop of PHerc1447 w062 under several input variants and compared with the PUBLISHED prediction of its sibling (seed 43) on the
same pixels (per 512 px tile correlation after 10 px blur, as dense_lib agreement). The published map is used only as this diagnostic.
usage: native_check.py"""
import sys, numpy as np, torch, cv2, tifffile
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/llm_labels")
import os; os.environ["A2_CKPT"] = f"{R}/models/ink9um/hybrid_3d2d-seed42/step-075000.pth"
from a2_common import *
D = f"{R}/data/pherc1447_w062"; v = np.load(f"{D}/sv_l0.npy", mmap_mode="r"); y0, x0, N = 640, 704, 3072
vol = np.asarray(v[:, y0:y0 + N, x0:x0 + N]); ne = vol[15] > 0
off = {k: tifffile.imread(f"{D}/official_{k}.tif")[y0:y0 + N, x0:x0 + N].astype(np.float32) / 255 for k in ("ink9um_hybrid", "argus_v3")}
model, tp = load_model(train=False)
def agree(M, C):
    Mb = cv2.GaussianBlur(M, (0, 0), 10); Cb = cv2.GaussianBlur(C, (0, 0), 10); t = []
    for i in range(6):
        for j in range(6):
            sl = (slice(i * 512, (i + 1) * 512), slice(j * 512, (j + 1) * 512))
            if ne[sl].mean() > 0.95: t.append(np.corrcoef(Mb[sl].ravel()[::7], Cb[sl].ravel()[::7])[0, 1])
    return float(np.mean(t))
def run(planes, clip=None):
    a = vol[planes]; a = np.minimum(a, clip) if clip else a
    vv = torch.from_numpy(np.pad(a, ((0, 0), (128, 128), (128, 128)), mode="reflect")).cuda(); return full_map(model, vv).astype(np.float32)
V = {"17 native layers 7..23": (list(range(7, 24)), None), "same, reversed": (list(range(23, 6, -1)), None), "same, clipped at 200": (list(range(7, 24)), 200),
     "16 layers 8..23 + last repeated": (list(range(8, 24)) + [23], None), "17 layers 6..22": (list(range(6, 23)), None), "17 layers 8..24": (list(range(8, 25)), None)}
out = {}
for name, (pl, clip) in V.items():
    M = run(pl, clip); out[name] = M; print(f"{name:34s} agreement with published ink9um (seed 43) {agree(M, off['ink9um_hybrid']):+.3f} | with argus-v3 {agree(M, off['argus_v3']):+.3f} | mean prob {M[ne].mean():.3f}", flush=True)
np.save("/tmp/claude-1000/-home-lucaswiman-personal-scrollprize/a6958616-0678-4e14-9e73-9c0207e21910/scratchpad/native_best.npy", out["17 native layers 7..23"].astype(np.float16))
