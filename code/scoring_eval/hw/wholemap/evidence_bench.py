"""Training-free handwriting measure on the benchmark frames: the frozen letter classifier's mean (1 - p(not a letter)) over the windows of
a frame, best of the 8 orientations (and the mean over orientations). No head, no real windows, no generated pages."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import wm, bench, holdout as Ho
ms = wm.load_letters(); dev = wm.dev
@torch.no_grad()
def ev(S, mode):
    out = np.zeros(len(S))
    for i in range(0, len(S), 128):
        x = torch.from_numpy(S[i:i + 128].astype(np.float32)).to(dev)[:, None]; e = []
        for v in wm.views(x):
            with torch.autocast("cuda", dtype=torch.bfloat16): p = torch.stack([wm.dense_probs(m, v).float() for m in ms]).mean(0)
            e.append((1 - p[:, 24]).mean((1, 2)))
        e = torch.stack(e); out[i:i + 128] = (e.max(0).values if mode == "best" else e.mean(0)).cpu().numpy()
    return out
rows = []
for mode in ("best", "mean"):
    fn = lambda S, mode=mode: ev(S, mode); name = f"letter evidence, no training ({mode} orientation)"
    bench.report(name, {g: fn(bench.B(g)["S"].reshape(-1, 192, 192)).reshape(bench.B(g)["S"].shape[:2]) for g in ("s1", "o3")}); W, _ = bench.windows(); print(name, "window AUROC", round(bench.window_auroc(fn(W)), 3)); rows.append(Ho.evaluate(name, fn))
print(Ho.HDR); print("\n".join(rows))
