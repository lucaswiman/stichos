"""Build held-out evaluation sets for D3 gates (CPU, once): E3 frames, T3 maps, T2 frames+judge, 104 rated tiles windows, L3 held-out frames."""
import sys, json, pickle, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/labeler")
from d3_common import *
from e3_score import boxes
import e1_core as E
from hs_core import NULLS, side_px, load_working
from frames import cut_frames
from score_raters import read_ratings
r192 = lambda P: cv2.resize(np.ascontiguousarray(P).astype(np.float32), (192, 192), interpolation=cv2.INTER_LINEAR)
O = {}
W = np.load(f"{R}/outputs/scoring_eval/E3/work_maps.npz"); cb, nb = boxes()
for nm in ("baseline", "noise20", "noise40", "zshift12"):
    O[f"e3_{nm}"] = np.stack([r192(W[nm][y:y + s, x:x + s].astype(np.float32) / 255) for y, x, s in nb])
T3 = ["loc0_block64", "loc0_colshift", "loc0_depthperm", "loc3_block64", "loc3_colshift", "loc3_depthperm", "loc0_real", "loc3_real"]
for nm in T3: O[f"t3_{nm}"] = cv2.resize(cv2.imread(f"{R}/outputs/scoring_eval/T3/maps/{nm}.png", 0), (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32)[None] / 255
t2 = pickle.load(open(f"{R}/outputs/scoring_eval/T2/frames.pkl", "rb"))["n"]; key = json.load(open(f"{R}/outputs/scoring_eval/T2/pairs_key/key.json"))
O["t2_off"] = np.stack([r192(t2["off"][k["frame_index"]].astype(np.float32) / 255) for k in key]); O["t2_p1"] = np.stack([r192(t2["p1"][k["frame_index"]].astype(np.float32) / 255) for k in key])
rt = {int(r["tile"]): int(r["rating"]) for r in __import__("csv").DictReader(open(f"{R}/outputs/fable_labels/pairs_T2.csv"))}
# judge: +1 if p1 preferred (clear=2, slight=1 weights): rating 0 left clearly,1 left slightly,2 right slightly,3 right clearly
jp = []
for k in key:
    r = rt[int(k["tile"])]; left_better = r in (0, 1); strength = 2 if r in (0, 3) else 1; p1_left = k["official_side"] == "right"
    jp.append(strength * (1 if (left_better == p1_left) else -1))
O["t2_judge_p1"] = np.array(jp)
# 104 rated tiles
aw, vw, s = load_working(); FR = {f["id"]: f for f in cut_frames(aw, vw, s)}; k104 = json.load(open(f"{R}/outputs/handwriting_score/rating_sheet_answer_key.json")); n1 = side_px(1.0)
wins = []; owner = []; kind = []; tiles = []
for t in k104:
    f = FR[t["fid"]]; y, x, sd = f["y"], f["x"], f["side"]; M = vw[y:y + sd, x:x + sd]; Pf = aw[y:y + sd, x:x + sd] * M
    if t["kind"] == "null": Pf = NULLS[t["null"]](Pf, M, np.random.default_rng(t["seed"]))
    got = 0
    for yy in np.linspace(0, sd - n1, 3).astype(int):
        for xx in np.linspace(0, sd - n1, 3).astype(int):
            Mw = M[yy:yy + n1, xx:xx + n1]
            if Mw.mean() >= 0.8: wins.append(r192(Pf[yy:yy + n1, xx:xx + n1])); owner.append(len(tiles)); got += 1
    tiles.append(t["tile"]); kind.append(t["kind"])
O["s104_win"] = np.stack(wins); O["s104_owner"] = np.array(owner); O["s104_kind"] = np.array(kind); O["s104_tile"] = np.array(tiles)
O["s104_fable"] = np.array([read_ratings(f"{R}/outputs/fable_labels/ratings_104.csv", "rating").get(int(t), -1) for t in tiles])
ap = json.load(open(f"{R}/outputs/scorer_loss/D3/l3_ap.json")) if __import__("os").path.exists(f"{R}/outputs/scorer_loss/D3/l3_ap.json") else None
np.savez_compressed(f"{R}/outputs/scorer_loss/D3/evalsets.npz", **O); print({k: v.shape for k, v in O.items()})
