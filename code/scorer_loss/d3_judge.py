"""Build judge-label training items (with-judge variant of L). usage: d3_judge.py LTAG  -> D3/judge.npz
singles: Fable 0-3 ratings of 150 LimeGS tiles + S1 (+ J4 single repeats); pairs: S2, J1 (+ J4 pair repeats), judged L3 pairs on train frames (weight 0.25, intercept per comparison type)."""
import sys, csv, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from d3_common import *
tag = sys.argv[1]; Pn, Mn, LAB, rows = limegs(); idx = {r["id"]: i for i, r in enumerate(rows)}; Zd = np.load(f"{D3}/d3_data.npz", allow_pickle=True); pid = Zd["pid"]
ap = json.load(open(f"{D3}/l3_ap.json")); TR = {f for f, s in enumerate(ap["seg"]) if s in ap["train_segs"]}
PS = []; SG = []; PR = []
def add(P): PS.append(np.asarray(P, np.float16)); return len(PS) - 1
key = {int(k["tile"]): k for k in json.load(open(f"{R}/outputs/hs_v2/limegs_key/key.json"))}
for r in csv.DictReader(open(f"{R}/outputs/fable_labels/ratings_limegs.csv")):
    k = key[int(r["tile"])]; i = idx[k["id"]]; SG.append((add(to192(Pn[i])), float(r["rating"]), 1.0, pid[i], i))
S = np.load(f"{D3}/s1s2_items_{tag}.npz"); kS = json.load(open(f"{OUT}/pairs_key/r1_singles/key.json")); kP = json.load(open(f"{OUT}/pairs_key/r1_pairs/key.json"))
import os
rs = f"{R}/outputs/fable_labels/pairs_SL_r1_singles.csv"; rp = f"{R}/outputs/fable_labels/pairs_SL_r1_pairs.csv"; nS = nP = 0
if os.path.exists(rs):
    rat = {int(r["tile"]): int(r["rating"]) for r in csv.DictReader(open(rs))}; cache = {}
    for k in kS:
        t = int(k["tile"]); 
        if t in rat:
            s = k["src"]; cache.setdefault(s, add(S["S1"][s])); SG.append((cache[s], float(rat[t]), 1.0, -1, -1)); nS += 1
if os.path.exists(rp):
    rat = {int(r["tile"]): int(r["rating"]) for r in csv.DictReader(open(rp))}; ca = {}
    for k in kP:
        t = int(k["tile"]); st = k["set"]
        if t not in rat: continue
        base = st.split(":")[-1]
        if base.startswith("S2"): A, B = S["S2A"][k["src"]], S["S2B"][k["src"]]
        else: A, B = S["J1A"][k["src"]], S["J1B"][k["src"]]
        r_ = rat[t]; left_better = r_ in (0, 1); aleft = k["A_side"] == "left"; pa = 0.95 if r_ in (0, 3) else 0.75; tg = pa if left_better == aleft else 1 - pa
        PR.append((add(A), add(B), tg, 1.0, -1, 0, -1, -1)); nP += 1
# judged L3 pairs (train frames only)
M3 = {}; r_ = lambda m: cv2.resize(m.astype(np.float32), (192, 192), interpolation=cv2.INTER_AREA); cty = {}
kk = json.load(open(f"{R}/outputs/scoring_eval/L3/pairs_key/key.json")); rat = {int(r["tile"]): int(r["rating"]) for r in csv.DictReader(open(f"{R}/outputs/fable_labels/pairs_L3.csv"))}; nL3 = 0
for k in kk:
    if k["frame"] not in TR: continue
    t = int(k["tile"]); a, b = k["member_a"], k["member_b"]
    for m in (a, b): M3.setdefault(m, np.load(f"{R}/outputs/scoring_eval/L3/maps/{m}.npy", mmap_mode="r"))
    rr = rat[t]; left_better = rr in (0, 1); aleft = k["a_side"] == "left"; pa = 0.95 if rr in (0, 3) else 0.75; tg = pa if left_better == aleft else 1 - pa
    ct = cty.setdefault((a, b), len(cty)); PR.append((add(r_(M3[a][k["frame"]])), add(r_(M3[b][k["frame"]])), tg, 0.25, -1, 0, -1, ct)); nL3 += 1
print("singles", len(SG), "(S1 rated:", nS, ") pairs", len(PR), "(S2/J1:", nP, "L3:", nL3, ") ctypes", len(cty))
np.savez(f"{D3}/judge.npz", PS=np.stack(PS), single=np.array(SG, np.float64), pairs=np.array(PR, np.float64))
