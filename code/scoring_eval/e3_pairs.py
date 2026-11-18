"""Blind pair tiles for human judging. usage: e3_pairs.py LEVEL..."""
import sys, json, os, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E3"
sys.path.insert(0, f"{R}/code/scoring_eval"); from e3_score import boxes, SC
cb, nb = boxes(); rng = np.random.default_rng(42)
frames = [k for k in range(64) if ((k // 8) + (k % 8)) % 2 == 0]       # checkerboard of the 8x8 grid: 32 frames spread over the crop
levels = sys.argv[1:]; imgs = {"baseline": cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0)}
for l in levels: imgs[l] = cv2.imread(f"{O}/pred_{l}.png", 0)
items = [(l, f) for l in levels for f in frames]; order = rng.permutation(len(items)); os.makedirs(f"{O}/pairs/tiles", exist_ok=True); os.makedirs(f"{O}/pairs_key", exist_ok=True); key = []
def crop(name, f):
    y, x, s = nb[f]; y0, x0, S = int(round(y / SC)), int(round(x / SC)), int(round(s / SC))
    return cv2.resize(imgs[name][y0:y0 + S, x0:x0 + S], (640, 640), interpolation=cv2.INTER_AREA)
for n, idx in enumerate(order):
    l, f = items[idx]; a, b = crop("baseline", f), crop(l, f)
    base_left = bool(rng.random() < 0.5); mir = bool(rng.random() < 0.5)
    L, Rr = (a, b) if base_left else (b, a)
    if mir: L, Rr = L[:, ::-1], Rr[:, ::-1]
    cv2.imwrite(f"{O}/pairs/tiles/{n:03d}.png", np.hstack([L, np.full((640, 6), 128, np.uint8), Rr]))
    key.append(dict(tile=f"{n:03d}", level=l, frame=int(f), baseline_side="left" if base_left else "right", mirrored=mir))
json.dump(key, open(f"{O}/pairs_key/key.json", "w"), indent=1); print(len(key), "tiles")
