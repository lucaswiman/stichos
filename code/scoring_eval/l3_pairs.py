"""Blind judge pair tiles. usage: l3_pairs.py A:B [A:B ...]  (A = nominally better member per truth). 24 frames per pair, all shuffled together."""
import sys, json, os, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/L3"
pairs = [p.split(":") for p in sys.argv[1:]]; rng = np.random.default_rng(42); NF = 48
maps = {n: np.load(f"{O}/maps/{n}.npy") for n in {x for p in pairs for x in p}}
items = []
for a, b in pairs:
    for f in rng.permutation(NF)[:24]: items.append((a, b, int(f)))
order = rng.permutation(len(items)); os.makedirs(f"{O}/pairs/tiles", exist_ok=True); os.makedirs(f"{O}/pairs_key", exist_ok=True); key = []
def crop(n, f): return cv2.resize((maps[n][f].astype(np.float32) * 255).clip(0, 255).astype(np.uint8), (640, 640), interpolation=cv2.INTER_AREA)
for n, idx in enumerate(order):
    a, b, f = items[idx]; ia, ib = crop(a, f), crop(b, f); a_left = bool(rng.random() < 0.5); mir = bool(rng.random() < 0.5)
    L, Rr = (ia, ib) if a_left else (ib, ia)
    if mir: L, Rr = L[:, ::-1], Rr[:, ::-1]
    cv2.imwrite(f"{O}/pairs/tiles/{n:03d}.png", np.hstack([L, np.full((640, 6), 128, np.uint8), Rr]))
    key.append(dict(tile=f"{n:03d}", member_a=a, member_b=b, frame=f, a_side="left" if a_left else "right", mirrored=mir))
json.dump(key, open(f"{O}/pairs_key/key.json", "w"), indent=1); print(len(key), "tiles")
