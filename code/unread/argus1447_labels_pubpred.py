"""Put the published ink predictions of the label author on the map grid (PHerc. 1447 w058 / w060; YoussefMoNader/ink-8um-pherc1447-surfaces,
EVALUATION ONLY; 2026-11-20): predictions/v8in.png (base model ink-8um-v8in, never saw PHerc. 1447) and predictions/loo_<w>.png (the
fine-tune on the other two windings' labels, held out for this one), resampled from 8.64 to 9.6 um and cropped like the other maps
-> <wrap>/maps/v8in.npy, ymnloo.npy. A second, independent strong model's map on the label grid, to repeat the tracing test on.
usage: argus1447_labels_pubpred.py"""
import json, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"
for w in ("w058", "w060"):
    D = f"{R}/data/pherc1447_ymn_{w}"; (y0, x0), (h, wd) = (lambda c: (c["origin"], c["shape"]))(json.load(open(f"{D}/maps/crop.json"))); H, W = np.load(f"{D}/ct96.npy", mmap_mode="r").shape[:2]; ne = np.load(f"{D}/valid96.npy")
    for src, dst in ((f"v8in", "v8in"), (f"loo_{w}", "ymnloo")):
        p = cv2.imread(f"{D}/predictions/{src}.png", 0); assert p is not None and p.shape == np.load(f"{D}/sv_l0.npy", mmap_mode="r").shape[1:], src
        q = cv2.resize(p.astype(np.float32) / 255, (W, H), interpolation=cv2.INTER_AREA); q[~ne] = 0; out = np.zeros((h, wd), np.float32); s = q[y0:y0 + h, x0:x0 + wd]; out[:s.shape[0], :s.shape[1]] = s; np.save(f"{D}/maps/{dst}.npy", out.astype(np.float16)); print(w, dst, out.shape, "share > 0.5: %.3f" % (out > 0.5).mean(), flush=True)
