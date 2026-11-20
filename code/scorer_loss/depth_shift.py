"""Was the Scroll 1 gain a depth re-centring? (2026-11-20) The UNADAPTED weak model (and optionally adapted weights) is run with its 17 input
planes shifted along depth by k planes (9.6 um each; edge planes repeated), and the map scored against the reference (Scroll 1: standard
model's map via dense_lib; other scrolls: <section>/ref.npy). If a shift alone recovers most of what the label-free adaptation gained on
Scroll 1, the adaptation was mostly finding the right depth for that segment.
usage: A2_REGION=<region|section> depth_shift.py [NAME=weights.pt ...]"""
import sys, os, numpy as np, torch, cv2
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scorer_loss")
from a2_common import *
import dense_lib as DL
reg = REG or "r1"; ct = np.load(f"{PILOT}/s1_ds4_16pl.npy"); ne = ct.max(-1) > 0
if os.path.exists(f"{PILOT}/ref.npy"):
    REFM = np.load(f"{PILOT}/ref.npy").astype(np.float32); Cb = cv2.GaussianBlur(REFM, (0, 0), 10)
    def score(M):
        Mb = cv2.GaussianBlur(M, (0, 0), 10); t = [np.corrcoef(Mb[i:i + 512, j:j + 512].ravel()[::7], Cb[i:i + 512, j:j + 512].ravel()[::7])[0, 1] for i in range(0, 3072, 512) for j in range(0, 3072, 512) if ne[i:i + 512, j:j + 512].mean() > 0.95 and (REFM[i:i + 512, j:j + 512] > 0.5).mean() >= 0.03]; return float(np.mean(t))
else:
    ref = DL.Ref(reg); score = lambda M: float(ref(M)["all"])
model, tp = load_model(train=False); allp = dict(model.named_parameters()); base = {n: p.detach().clone() for n, p in allp.items()}
def run(k):
    idx = np.clip(np.arange(17) + k, 0, 15); v = torch.from_numpy(np.pad(ct, ((128, 128), (128, 128), (0, 0)), mode="reflect")[:, :, idx]).cuda().permute(2, 0, 1).contiguous(); return score(full_map(model, v).astype(np.float32))
for name, path in [("weak", None)] + [a.split("=", 1) for a in sys.argv[1:]]:
    for n, p in allp.items(): p.data.copy_(base[n])
    if path:
        for n, t in torch.load(path, map_location="cpu").items(): allp[n].data.copy_(t.to(allp[n].device))
    print(f"{reg} {name:8s} agreement by depth shift (planes; + = deeper layers): " + "  ".join(f"{k:+d}: {run(k):.3f}" for k in range(-4, 5)), flush=True)
