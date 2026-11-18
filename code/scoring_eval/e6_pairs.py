"""E6 blind pair tiles: 3 comparisons x 16 frames (balanced over scrolls 5/5/6 rotating). 1286x640; random side; shared random mirror; each half 1..99.5 pct stretch on its own.
usage: e6_pairs.py   (comparison ii uses E6/fooled.json largest |dAP| else k5_sig0.1_seed1)"""
import sys, json, os, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E6"; rng = np.random.default_rng(66)
fr = json.load(open(f"{R}/outputs/scoring_eval/L3/frames.json")); scr = np.array([0 if "814" in f["seg"] else 1 if "841" in f["seg"] else 2 for f in fr])
fo = json.load(open(f"{O}/fooled.json"))["fooled"]; cb = fo[0] if fo else "k5_sig0.1_seed1"
cmps = [("base", "k1_s0.84"), ("base", cb), ("base", "k2_d0.75")]; print("comparisons", cmps)
maps = {n: np.load(f"{O}/maps/{n}.npy") for n in {x for c in cmps for x in c}}
items = []
for ci, c in enumerate(cmps):
    cnt = [5, 5, 5]; cnt[ci % 3] += 1
    for s in range(3): items += [(c, int(f)) for f in rng.permutation(np.where(scr == s)[0])[:cnt[s]]]
order = rng.permutation(len(items)); os.makedirs(f"{O}/pairs/tiles", exist_ok=True); os.makedirs(f"{O}/pairs_key", exist_ok=True); key = []
def crop(n, f):
    a = cv2.resize(maps[n][f].astype(np.float32), (640, 640), interpolation=cv2.INTER_AREA); lo, hi = np.percentile(a, [1, 99.5])
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
for n, idx in enumerate(order):
    (ca, cb_), f = items[idx]; a, b = crop(ca, f), crop(cb_, f); al = bool(rng.random() < 0.5); mir = bool(rng.random() < 0.5)
    L, Rr = (a, b) if al else (b, a)
    if mir: L, Rr = L[:, ::-1], Rr[:, ::-1]
    cv2.imwrite(f"{O}/pairs/tiles/{n:03d}.png", np.hstack([L, np.full((640, 6), 128, np.uint8), Rr]))
    key.append(dict(tile=f"{n:03d}", config_a=ca, config_b=cb_, a_side="left" if al else "right", mirrored=mir, frame=f))
json.dump(key, open(f"{O}/pairs_key/key.json", "w"), indent=1); print(len(key), "tiles")
