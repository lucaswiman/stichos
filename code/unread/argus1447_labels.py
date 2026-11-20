"""Score ink maps against the refined human labels of PHerc. 1447 w058 / w060 (YoussefMoNader/ink-8um-pherc1447-surfaces, EVALUATION ONLY;
2026-11-20). Maps and labels on the label grid (argus1447_labels_prep.py, argus1447_labels_maps.sh). Two questions:
(1) Is there anything to find where argus-v3 finds no letters? Each 256 px cell gets the letter score (arrangement contrast, LetterSeg fold A)
    of the baseline argus map in the 1 cm frame centred on it (a1447_lib.py: mean over 4 shuffles; frames >= 90% non-empty); cells are grouped: no letters (<= 0), between,
    letters (>= 0.10). Per group, inside the certainty mask: labelled area, share labelled ink, and how baseline argus does there.
(2) Did the label-free adaptation of section 34 find more of the labelled ink? Per map: AUC and average precision (threshold-free), share of
    labelled ink above 0.5 (recall) and share of labelled no-ink above 0.5 (false ink), over the whole mask and inside each group.
Note the adapted models trained WITHOUT labels on sections of these same two windings (open-data render), the most favourable setting.
usage: argus1447_labels.py NAME [NAME ...]  ('argus' always first) -> outputs/scorer_loss/argus1447_labels.md / .json"""
import sys, json, numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import letterseg as LSM, pages as PG
sys.path.insert(0, f"{R}/code/unread"); import a1447_lib as LIB
WR = LIB.WR; GR = LIB.GR; names = ["argus"] + [n for n in sys.argv[1:] if n != "argus"]; DATA = {w: LIB.load(w) for w in WR}
for w in WR: d = DATA[w]; cells = lambda k: int((d["grp"][128::256, 128::256] == k).sum()); gs = [cells(k) for k in range(3)]; print(w, "cells: no letters", gs[0], "between", gs[1], "letters", gs[2], "| labelled share of each group's area:", [round(float(d["sel"][k].sum() / max((d["grp"] == k).sum(), 1)), 3) for k in range(3)], flush=True)
def sel(w, gi): return DATA[w]["sel"][gi]
res = {}
for n in names:
    res[n] = {}
    for scope in WR + ("both",):
        ws = WR if scope == "both" else (scope,); r = {}
        for gi, gn in enumerate(GR):
            y = np.concatenate([DATA[w]["lab"][sel(w, gi)] for w in ws]); p = np.concatenate([np.load(f"{DATA[w]['D']}/maps/{n}.npy", mmap_mode="r")[sel(w, gi)].astype(np.float32) for w in ws])
            ok = y.any() and (~y).any(); r[gn] = dict(area_cm2=float(sum((DATA[w]["grp"] == gi).sum() if gi < 3 else (DATA[w]["grp"] >= 0).sum() for w in ws) * 9.216e-7), px=int(y.size), cm2=float(y.size * 9.216e-7), ink_share=float(y.mean()) if y.size else None, auc=float(roc_auc_score(y, p)) if ok else None, ap=float(average_precision_score(y, p)) if ok else None,
                                                     recall=float((p[y] > 0.5).mean()) if y.any() else None, false_ink=float((p[~y] > 0.5).mean()) if (~y).any() else None)
        res[n][scope] = r
    print(n, {g[:10]: (round(v["auc"], 3) if v["auc"] is not None else None) for g, v in res[n]["both"].items()}, flush=True)
json.dump(res, open(f"{R}/outputs/scorer_loss/argus1447_labels.json", "w"), indent=1)
f = lambda v, s="{:.3f}": "" if v is None else s.format(v); L = ["Refined human labels of PHerc. 1447 w058 / w060 (inside the certainty mask). Groups: 256 px cells by the baseline argus letter score of the 1 cm frame centred on them.", "", "### (1) Is there labelled ink where argus finds no letters? Baseline argus-v3 per group", "", "| Winding | Group | area, cm2 | of which labelled, cm2 | share of labelled area that is ink | argus AUC | argus AP | labelled ink above 0.5 | labelled no-ink above 0.5 |", "|---|---|---|---|---|---|---|---|---|"]
for scope in WR + ("both",):
    for gn in GR: v = res["argus"][scope][gn]; L.append(f"| {scope} | {gn} | {v['area_cm2']:.1f} | {v['cm2']:.2f} | {f(v['ink_share'])} | {f(v['auc'])} | {f(v['ap'])} | {f(v['recall'])} | {f(v['false_ink'])} |")
for gn in (GR[0], GR[2], GR[3]):
    L += ["", f"### (2) Every map, both windings pooled: {gn}", "", "| Map | AUC | AP | labelled ink above 0.5 | labelled no-ink above 0.5 | AUC w058 | AUC w060 |", "|---|---|---|---|---|---|---|"]
    for n in names: v = res[n]["both"][gn]; L.append(f"| {n} | {f(v['auc'])} | {f(v['ap'])} | {f(v['recall'])} | {f(v['false_ink'])} | {f(res[n]['w058'][gn]['auc'])} | {f(res[n]['w060'][gn]['auc'])} |")
open(f"{R}/outputs/scorer_loss/argus1447_labels.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
