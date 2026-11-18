"""Score the cached rank maps with each arm (5 folds x 8 views, blur 0). usage: hw_score.py ARM... -> outputs/scoring_eval/HW/ARM/scores.npz"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hw_model as H
O = f"{H.R}/outputs/scoring_eval/HW"; dev = torch.device("cuda")
for arm in sys.argv[1:]:
    ms = H.load_arm(arm, dev); out = {}
    for tag in ("e4", "e5", "e6"):
        Z = np.load(f"{O}/cache_{tag}.npz"); S = Z["S"]; n, k = S.shape[:2]; X = S.reshape(n * k, 192, 192); sc = np.zeros(n * k)
        with torch.no_grad():
            for i in range(0, len(X), 64):
                xb = torch.from_numpy(X[i:i + 64].astype(np.float32)).to(dev)[:, None]
                sc[i:i + 64] = sum(H.views_logit(m, xb) for m in ms).cpu().numpy() / len(ms)
        out[tag] = sc.reshape(n, k); out[tag + "_names"] = Z["names"]
    os.makedirs(f"{O}/{arm}", exist_ok=True); np.savez(f"{O}/{arm}/scores.npz", **out); print(arm, {t: round(float(out[t].mean()), 3) for t in ("e4", "e5", "e6")}, flush=True)
