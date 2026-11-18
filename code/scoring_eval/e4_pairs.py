"""E4 blind pair tiles. usage: e4_pairs.py CFG_A:CFG_B x4  (16 frames x 4 comparisons = 64 tiles). 1286x640, random side, shared random mirror,
per-side 1..99 percentile stretch (applied to every tile so intensity cannot give a config away), shuffled order, key in pairs_key/."""
import sys, json, os, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E4"
sys.path.insert(0, f"{R}/code/scoring_eval"); from e3_score import boxes, SC
cb, nb = boxes(); rng = np.random.default_rng(4242)
T = json.load(open(f"{O}/truth/base256.json"))["frames_n"]; okf = [r["frame"] for r in T if r["ok"]]
frames = [okf[int(i)] for i in np.linspace(0, len(okf) - 1, 16).round()]
cmps = [a.split(":") for a in sys.argv[1:]]; assert len(cmps) == 4
names = sorted({n for c in cmps for n in c}); imgs = {n: cv2.imread(f"{O}/maps/{n}.png", 0) for n in names}
items = [(c, f) for c in cmps for f in frames]; order = rng.permutation(len(items)); os.makedirs(f"{O}/pairs/tiles", exist_ok=True); os.makedirs(f"{O}/pairs_key", exist_ok=True); key = []
def crop(n, f):
    y, x, s = nb[f]; y0, x0, S = int(round(y / SC)), int(round(x / SC)), int(round(s / SC))
    a = cv2.resize(imgs[n][y0:y0 + S, x0:x0 + S], (640, 640), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(a, [1, 99]); return np.clip((a - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
for n, idx in enumerate(order):
    (ca, cb_), f = items[idx]; a, b = crop(ca, f), crop(cb_, f)
    a_left = bool(rng.random() < 0.5); mir = bool(rng.random() < 0.5)
    L, Rr = (a, b) if a_left else (b, a)
    if mir: L, Rr = L[:, ::-1], Rr[:, ::-1]
    cv2.imwrite(f"{O}/pairs/tiles/{n:03d}.png", np.hstack([L, np.full((640, 6), 128, np.uint8), Rr]))
    key.append(dict(tile=f"{n:03d}", config_a=ca, config_b=cb_, a_side="left" if a_left else "right", mirrored=mir, frame=int(f)))
json.dump(key, open(f"{O}/pairs_key/key.json", "w"), indent=1); print(len(key), "tiles")
