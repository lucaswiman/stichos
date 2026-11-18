"""Pairwise judge images: baseline vs LEVEL on 32 native frames, both orders, random shared mirror. usage: e3_judge_imgs.py LEVEL"""
import sys, json, numpy as np, cv2, os
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E3"; lvl = sys.argv[1]
sys.path.insert(0, f"{R}/code/scoring_eval"); from e3_score import boxes
maps = np.load(f"{O}/work_maps.npz"); A, B = maps["baseline"].astype(np.float32), maps[lvl].astype(np.float32)
cb, nb = boxes(); rng = np.random.default_rng(0); sel = sorted(rng.choice(len(nb), 32, replace=False).tolist())
d = f"{O}/judge_{lvl}"; os.makedirs(d, exist_ok=True); key = []
for k, fi in enumerate(sel):
    y, x, s = nb[fi]; a, b = A[y:y + s, x:x + s], B[y:y + s, x:x + s]
    pool = np.sort(np.concatenate([a.ravel(), b.ravel()]))
    tm = lambda im: (np.searchsorted(pool, im, side="left") / len(pool) * 255).astype(np.uint8)   # same rank curve for both
    ta, tb = [cv2.resize(tm(im), None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC) for im in (a, b)]
    for order in (0, 1):
        l, r = (ta, tb) if order == 0 else (tb, ta)
        if rng.random() < 0.5: l, r = l[:, ::-1], r[:, ::-1]
        img = np.hstack([l, np.full((l.shape[0], 12), 128, np.uint8), r]); name = f"p{k:02d}_{order}"
        cv2.imwrite(f"{d}/{name}.png", img); key.append(dict(name=name, frame=fi, baseline_side="L" if order == 0 else "R"))
json.dump(key, open(f"{O}/judge_{lvl}_key.json", "w")); print(len(key), "images in", d)
