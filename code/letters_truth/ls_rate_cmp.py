"""The same adaptation maps as ls_rate.py, rated by the earlier scorers (Idea 5, current scorer) for comparison. usage: ls_rate_cmp.py TAG"""
import sys, json, numpy as np
from scipy.stats import spearmanr
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import wtl_lib as WL, holdout as Ho
fn5 = Ho.idea5_fn("idea5_linear"); fnR = Ho.arm_fn("R192"); pos = [(y, x) for y in range(0, 2049, 256) for x in range(0, 2049, 256)]; d = json.load(open(f"{R}/outputs/letterseg/ls_rate_{sys.argv[1]}.json")); out = {}
for r, rows in d.items():
    names = [x[0] for x in rows]; ag = [x[1] for x in rows]; i5 = []; rr = []
    for k in names:
        P = np.load(f"{R}/outputs/scorer_loss/wtl/P0_{r}.npy" if k == "weak" else f"{R}/outputs/scorer_loss/maps/{r}_{k}.npy").astype(np.float32); i5.append(float(np.mean(WL.frame_values(P, pos, fn5)))); rr.append(float(np.mean(WL.frame_values(P, pos, fnR))))
    c = dict(shape=spearmanr(ag, [-x[2] for x in rows]).correlation, peak=spearmanr(ag, [x[3] for x in rows]).correlation, both=spearmanr(ag, [x[3] - x[2] for x in rows]).correlation, idea5=spearmanr(ag, i5).correlation, current=spearmanr(ag, rr).correlation); out[r] = c
    print(r, f"{len(rows)} maps; rank correlation with agreement: shape diversity {c['shape']:+.2f}, peak strength {c['peak']:+.2f}, peak minus similarity {c['both']:+.2f}, Idea 5 {c['idea5']:+.2f}, current scorer {c['current']:+.2f}", flush=True)
    print("   ", [(k, round(a, 2), round(v, 2)) for k, a, v in zip(names, ag, i5)], flush=True)
json.dump(out, open(f"{R}/outputs/letterseg/ls_rate_cmp_{sys.argv[1]}.json", "w"), indent=1)
