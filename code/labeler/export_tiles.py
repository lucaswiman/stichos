"""Export each tile of the blind rating sheet as its own PNG (same tiles/order as make_sheet.py's answer key)."""
import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/handwriting_score")
from frames import *  # load_working, cut_frames, NULLS
HS = "/home/lucaswiman/personal/scrollprize/outputs/handwriting_score"
OUT = "/home/lucaswiman/personal/scrollprize/outputs/labeler/tiles"
aw, vw, S0 = load_working(); FR = {f["id"]: f for f in cut_frames(aw, vw, S0)}
key = json.load(open(f"{HS}/rating_sheet_answer_key.json"))
T = 640
for t in key:
    f = FR[t["fid"]]; y, x, sd = f["y"], f["x"], f["side"]
    Pf = aw[y:y+sd, x:x+sd] * vw[y:y+sd, x:x+sd]; M = vw[y:y+sd, x:x+sd]
    if t["kind"] == "null": Pf = NULLS[t["null"]](Pf, M, np.random.default_rng(t["seed"]))
    g = (cv2.resize(np.clip(Pf / 0.9, 0, 1), (T, T), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
    cv2.imwrite(f"{OUT}/{t['tile']:03d}.png", g)
print(len(key), "tiles exported")
