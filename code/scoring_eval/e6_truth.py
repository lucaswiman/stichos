"""E6 truth per config: per-frame AP/AUROC on labelled px + pooled AP over all labelled px (run only after all maps+scores exist). usage: e6_truth.py NAME... -> E6/truth/NAME.json"""
import sys, json, os, numpy as np
from sklearn.metrics import average_precision_score
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import l3_score as S
R = S.R; O = f"{R}/outputs/scoring_eval/E6"; LAB = np.load(S.O / "frame_lab.npy")
for name in sys.argv[1:]:
    PP = np.load(f"{O}/maps/{name}.npy"); t = [S.truth(PP[i].astype(np.float32), LAB[i]) for i in range(len(PP))]
    ys = np.concatenate([LAB[i][LAB[i] > 0] == 2 for i in range(len(PP))]); ps = np.concatenate([PP[i][LAB[i] > 0].astype(np.float32) for i in range(len(PP))])
    json.dump(dict(frames=[{k: float(v) for k, v in x.items()} for x in t], pooled_ap=float(average_precision_score(ys, ps))), open(f"{O}/truth/{name}.json", "w")); print(name, "AP %.4f" % np.mean([x["ap"] for x in t]), flush=True)
