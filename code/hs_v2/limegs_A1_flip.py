"""Mirror-invariant A1 on LimeGS: multi-scale T10 (no nulls, m0 only) for old / hard-neg / flip-trained ensembles,
each with and without flip-averaged scoring. AUROC on all windows and on the 150 blind rater tiles, alone and
rank-combined with the B1+B2 score.  python -I limegs_A1_flip.py"""
import sys, os, json, time, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/handwriting_score"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hs_core import rank_maps
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import msdet
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/hs_v2"
OLD = ["A_plain", "B_curriculum", "C_realbg", "F_curriculum_center"]
HN = OLD + ["I_realbg_hn", "J_center_hn", "K_center_hnlite", "L_realbg_hnlite"]
FL = [m for m in ["FA_plain", "FB_curriculum", "FC_realbg", "FF_curriculum_center", "FK_center_shuf", "FL_realbg_shuf"] if os.path.exists(msdet.run_path(m))]
D = np.load(f"{O}/limegs_frames.npz"); Pn, Mn = D["Pn"], D["Mn"]; H = 64
if os.environ.get("LIM"): Pn = Pn[:int(os.environ["LIM"])]
rows = json.load(open(f"{O}/limegs_key/all_windows.json"))[:len(Pn)]
y = np.array([r["label"] == "positive" for r in rows])
ENS = {}
for fl in (False, True):
    E = msdet.Ens(OLD + HN[4:] + FL, flip=fl); ix = E.index
    ENS[fl] = (E, {"OLD": ix(OLD), "HN8": ix(HN), "FLIP6": ix(FL), "FLIP_noHN4": ix(FL[:4])})
T = {}; t0 = time.time()
for i in range(len(Pn)):
    S = rank_maps(Pn[i].astype(np.float32), Mn[i])[1]
    for fl, (E, sub) in ENS.items():
        r = msdet.detect(E, S, Mn[i], H, sub, mirror=0)
        for k, v in r.items(): T.setdefault(f"{k}{'+flipscore' if fl else ''}", []).append(v["T10"])
    if i % 100 == 0: print(i, round(time.time() - t0), flush=True)
T = {k: np.array(v) for k, v in T.items()}
if os.environ.get("LIM"): raise SystemExit(f"smoke ok {[(k, v[:3]) for k, v in T.items()]}")
np.savez(f"{O}/limegs_A1_flip.npz", **T)
# B1+B2 score from the existing analysis (exec its preamble up to the A1 section)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "limegs_analyze.py")).read().split("ENS = [k for k")[0]
src += """
Z, ZMIN = {}, {}
for k in nul: Z[k], ZMIN[k] = zset(sig[k], nul[k], APPL[k[:2]])
zb = np.nanmean(np.stack([ZMIN["B1_2cm"], ZMIN["B2_1cm"]]), 0)
"""
g = {}; exec(src, g); hsb = g["zb"]
key = json.load(open(f"{O}/limegs_key/key.json")); id2i = {r["id"]: i for i, r in enumerate(rows)}
blind = np.array([id2i[k["id"]] for k in key])
def auc(s, m): ok = np.isfinite(s[m]); return roc_auc_score(y[m][ok], s[m][ok])
allm = np.ones(len(y), bool); bm = np.zeros(len(y), bool); bm[blind] = True
out = ["| score | AUROC all (n=%d) | AUROC 150 rater tiles | rank-avg with B1+B2: all / 150 |" % len(y), "|---|---|---|---|"]
out.append(f"| B1+B2 (HS_Bonly) | {auc(hsb, allm):.3f} | {auc(hsb, bm):.3f} | |")
rb = rankdata(np.nan_to_num(hsb, nan=np.nanmin(hsb)))
for k, s in T.items():
    c = rankdata(s) + rb
    out.append(f"| A1 {k} | {auc(s, allm):.3f} | {auc(s, bm):.3f} | {auc(c, allm):.3f} / {auc(c, bm):.3f} |")
md = "\n".join(out); print(md); open(f"{O}/limegs_A1_flip.md", "w").write(md + "\n")
