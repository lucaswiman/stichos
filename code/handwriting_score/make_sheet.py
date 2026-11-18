"""Blind shuffled contact sheet of 4 cm^2 frames (fixed physical scale) with 20% null catch trials and 10% duplicates."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frames import *
OUT = "/home/lucaswiman/personal/scrollprize/outputs/handwriting_score"
aw, vw, S0 = load_working(); FR = cut_frames(aw, vw, S0)
rng = np.random.default_rng(2024)
n = len(FR); nnull = int(round(0.2 * (n / 0.7))) ; ndup = int(round(0.1 * (n / 0.7)))
tiles = [dict(kind="real", fid=f["id"]) for f in FR]
for i in range(nnull):
    f = FR[rng.integers(n)]; tiles.append(dict(kind="null", null=["N3a", "N4", "N5a"][i % 3], fid=f["id"], seed=int(rng.integers(1e9))))
for i in rng.choice(n, ndup, replace=False): tiles.append(dict(kind="dup", fid=int(FR[i]["id"])))
rng.shuffle(tiles)
def img(t):
    f = FR[t["fid"]]; y, x, sd = f["y"], f["x"], f["side"]
    Pf = aw[y:y+sd, x:x+sd]; M = vw[y:y+sd, x:x+sd]; Pf = Pf * M
    if t["kind"] == "null": Pf = NULLS[t["null"]](Pf, M, np.random.default_rng(t["seed"]))
    return np.clip(Pf / 0.9, 0, 1)
T = 224; cols, rows = 7, 7; per = cols * rows; key = []
for sh in range((len(tiles) + per - 1) // per):
    canvas = np.full((rows * (T + 8) + 8, cols * (T + 8) + 8, 3), 60, np.uint8)
    for j, t in enumerate(tiles[sh * per:(sh + 1) * per]):
        idx = sh * per + j; r, c = divmod(j, cols)
        g = cv2.resize(img(t), (T, T), interpolation=cv2.INTER_AREA); g = (g * 255).astype(np.uint8)
        tile = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); cv2.rectangle(tile, (0, 0), (50, 22), (0, 0, 0), -1)
        cv2.putText(tile, f"{idx:03d}", (3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        canvas[8 + r * (T + 8):8 + r * (T + 8) + T, 8 + c * (T + 8):8 + c * (T + 8) + T] = tile
        key.append(dict(tile=idx, sheet=sh, **t))
    cv2.imwrite(f"{OUT}/rating_sheet_{sh + 1}.png", canvas)
json.dump(key, open(f"{OUT}/rating_sheet_answer_key.json", "w"), indent=1)
open(f"{OUT}/rating_template.csv", "w").write("tile,rating_0to3\n" + "".join(f"{k['tile']:03d},\n" for k in key))
print(len(tiles), "tiles;", len(key) // per + 1, "sheets")
