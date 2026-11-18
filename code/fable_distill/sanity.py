import sys, pickle, json, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/fable_distill"); from score import *
R = "/home/lucaswiman/personal/scrollprize"; Z = np.load(f"{R}/outputs/fable_distill/pairs.npz"); ms = load_d2()
# T2
o = pickle.load(open(f"{R}/outputs/scoring_eval/T2/t2_scores.pkl", "rb"))["n"]; pos = {i: j for j, i in enumerate(o["idx"])}
key = json.load(open(f"{R}/outputs/scoring_eval/T2/pairs_key/key.json")); ii = [pos[k["frame_index"]] for k in key]
a, b = logits_batch(ms, Z["T2_XA"]), logits_batch(ms, Z["T2_XB"])
print("T2 max|diff| p1", np.abs(a - o["p1"][0.0]["d2"][ii]).max(), "off", np.abs(b - o["off"][0.0]["d2"][ii]).max())
# L3
key = json.load(open(f"{R}/outputs/scoring_eval/L3/pairs_key/key.json")); a, b = logits_batch(ms, Z["L3_XA"]), logits_batch(ms, Z["L3_XB"]); da = []; db = []
for k, x, y in zip(key, a, b):
    da.append(x - pickle.load(open(f"{R}/outputs/scoring_eval/L3/scores/{k['member_a']}.pkl", "rb"))["d2_0"][k["frame"]]); db.append(y - pickle.load(open(f"{R}/outputs/scoring_eval/L3/scores/{k['member_b']}.pkl", "rb"))["d2_0"][k["frame"]])
print("L3 max|diff| A", np.abs(da).max(), "B", np.abs(db).max())
# E3: reference means from e3_d2 (blur0, 64 frames): base 6.81, noise40 2.80
sys.path.insert(0, f"{R}/code/scoring_eval"); from e3_score import boxes
W = np.load(f"{R}/outputs/scoring_eval/E3/work_maps.npz"); cb, nb = boxes()
for n in ("baseline", "noise40"):
    v = [d2_frame(ms, W[n][y:y + s, x:x + s].astype(np.float32) / 255) for y, x, s in nb]; print("E3", n, "mean logit over 64 frames", np.mean(v))
key = json.load(open(f"{R}/outputs/scoring_eval/E3/pairs_key/key.json")); a = logits_batch(ms, Z["E3_XA"]); print("E3 pair XA vs d2_frame baseline max diff", max(abs(x - d2_frame(ms, W["baseline"][nb[k["frame"]][0]:nb[k["frame"]][0] + nb[k["frame"]][2], nb[k["frame"]][1]:nb[k["frame"]][1] + nb[k["frame"]][2]].astype(np.float32) / 255)) for k, x in zip(key[:10], a[:10])))
