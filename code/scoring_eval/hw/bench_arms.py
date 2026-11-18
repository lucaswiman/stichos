"""Baseline rows: existing scorer arms (5 folds x 8 views on the rank map S) and trivial statistics. usage: bench_arms.py ARM..."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hw_model as H, bench
dev = torch.device("cuda")
def score_S(ms, S):
    n, k = S.shape[:2]; X = S.reshape(n * k, 192, 192); sc = np.zeros(n * k)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), 128):
            xb = torch.from_numpy(X[i:i + 128].astype(np.float32)).to(dev)[:, None]
            sc[i:i + 128] = sum(H.views_logit(m, xb).float() for m in ms).cpu().numpy() / len(ms)
    return sc.reshape(n, k)
if __name__ == "__main__":
    for arm in sys.argv[1:]:
        if arm == "trivial":
            for nm, f in (("mean probability", lambda P: P.mean((2, 3))), ("minus mean probability", lambda P: -P.mean((2, 3))), ("std of probability", lambda P: P.std((2, 3)))):
                bench.report("trivial: " + nm, {g: f(bench.B(g)["P"].astype(np.float32)) for g in ("s1", "o3")})
            continue
        ms = H.load_arm(arm, dev); bench.report(arm, {g: score_S(ms, bench.B(g)["S"]) for g in ("s1", "o3")})
