"""Regression checks. usage: regress.py MODEL_DIR|orig OUT.json
LimeGS OOF AUROC (each fold model on its own held-out panels), T3 nulls, T4 real-vs-synthetic (104 Scroll-1 tiles, 3x3 1cm windows, blur 0), E3 ink-fraction Spearman."""
import sys, json, glob, pickle, os, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/fable_distill"); from ftlib import *
sys.path.insert(0, f"{R}/code/scoring_eval"); sys.path.insert(0, f"{R}/code/handwriting_score"); sys.path.insert(0, f"{R}/code/labeler")
import e1_core as E
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
md = None if sys.argv[1] == "orig" else sys.argv[1]; ms = load_d2(md); res = {}
# 1. LimeGS OOF
oof = np.full(len(S_LG), np.nan); pf = []
for f in range(5):
    te = FOLDS[f][1]; oof[te] = logits_batch([ms[f]], S_LG[te]); pf.append(float(roc_auc_score(Y_LG[te], oof[te])) if len(set(Y_LG[te])) > 1 else np.nan)
res["limegs_oof_auroc"] = float(roc_auc_score(Y_LG, oof)); res["limegs_oof_per_fold"] = pf
# 2. T3
O3 = f"{R}/outputs/scoring_eval/T3/maps"; t3 = {}
for loc in (0, 3):
    for k in ("real", "block64", "depthperm", "colshift"):
        a = cv2.imread(f"{O3}/loc{loc}_{k}.png", 0); P = cv2.resize(a, (190, 190), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        t3[f"loc{loc}_{k}"] = d2_frame(ms, P)
res["t3"] = t3; res["t3_min_real_minus_max_null"] = min(t3[f"loc{l}_real"] for l in (0, 3)) - max(v for k, v in t3.items() if "real" not in k)
# 3. E3 ink-fraction Spearman (all 64 native frames / 32 frames not in the judged checkerboard)
from e3_score import boxes
W = np.load(f"{R}/outputs/scoring_eval/E3/work_maps.npz"); cb, nb = boxes(); sc = pickle.load(open(f"{R}/outputs/scoring_eval/E3/e3_scores.pkl", "rb"))["res"]
D2 = {n: np.array([d2_frame(ms, W[n][y:y + s, x:x + s].astype(np.float32) / 255) for y, x, s in nb]) for n in ("baseline", "noise20", "noise40", "zshift12")}
INK = {n: np.array([f[0.0]["ink"] for f in sc[n]["n"]]) for n in D2}; judged = np.array([((k // 8) + (k % 8)) % 2 == 0 for k in range(64)])
e3 = {}
for lv in ("noise20", "noise40", "zshift12"):
    dd = D2["baseline"] - D2[lv]; di = INK["baseline"] - INK[lv]
    e3[lv] = dict(all64=float(spearmanr(dd, di)[0]), unjudged32=float(spearmanr(dd[~judged], di[~judged])[0]), base_wins=float((dd > 0).mean()))
allD = np.concatenate([D2[n] for n in D2]); allI = np.concatenate([INK[n] for n in D2])
e3["pooled_level_score_vs_ink"] = float(spearmanr(allD, allI)[0]); e3["mean_logit"] = {n: float(v.mean()) for n, v in D2.items()}
noise = ("noise20", "noise40"); dd = np.concatenate([D2["baseline"] - D2[l] for l in noise]); di = np.concatenate([INK["baseline"] - INK[l] for l in noise]); e3["noise_pooled_diff_vs_ink_diff"] = float(spearmanr(dd, di)[0])
res["e3_ink"] = e3
# 4. T4 set 1 (Fable ratings only)
from hs_core import NULLS, side_px, load_working
from frames import cut_frames
aw, vw, s = load_working(); FR = {f["id"]: f for f in cut_frames(aw, vw, s)}
key = json.load(open(f"{R}/outputs/handwriting_score/rating_sheet_answer_key.json")); n1 = side_px(1.0); rows = []
import csv
FB = {int(r["tile"]): int(r["rating"]) for r in csv.DictReader(open(f"{R}/outputs/fable_labels/ratings_104.csv"))}
for t in key:
    f = FR[t["fid"]]; y, x, sd = f["y"], f["x"], f["side"]; M = vw[y:y + sd, x:x + sd]; Pf = aw[y:y + sd, x:x + sd] * M
    if t["kind"] == "null": Pf = NULLS[t["null"]](Pf, M, np.random.default_rng(t["seed"]))
    L = []
    for yy in np.linspace(0, sd - n1, 3).astype(int):
        for xx in np.linspace(0, sd - n1, 3).astype(int):
            Mw = M[yy:yy + n1, xx:xx + n1]
            if Mw.mean() >= 0.8: L.append(d2_frame(ms, Pf[yy:yy + n1, xx:xx + n1], Mw))
    rows.append((t["tile"], t["kind"], float(np.mean(L)) if L else np.nan))
kind = np.array([r[1] for r in rows]); v = np.array([r[2] for r in rows]); ok = np.isfinite(v)
pos, neg = v[ok & (kind != "null")], v[ok & (kind == "null")]
res["t4_auroc_real_dup_vs_null"] = float(((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean()))
rr = [(r[2], FB[r[0]]) for r in rows if r[1] == "real" and r[0] in FB and np.isfinite(r[2])]; res["t4_spearman_fable_real"] = float(spearmanr(*zip(*rr))[0])
json.dump(res, open(sys.argv[2], "w"), indent=1); print(json.dumps(res, indent=1))
