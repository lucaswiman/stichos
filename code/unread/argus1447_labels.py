"""Score ink maps against the refined human labels of PHerc. 1447 w058 / w060 (YoussefMoNader/ink-8um-pherc1447-surfaces, EVALUATION ONLY;
2026-11-20). Maps and labels on the label grid (argus1447_labels_prep.py, argus1447_labels_maps.sh). Two questions:
(1) Is there anything to find where argus-v3 finds no letters? Each 256 px cell gets the letter score (arrangement contrast, LetterSeg fold A)
    of the baseline argus map in the 1 cm frame centred on it (frames >= 90% non-empty); cells are grouped: no letters (<= 0), between,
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
net = LSM.load("foldA"); WR = ("w058", "w060"); names = ["argus"] + [n for n in sys.argv[1:] if n != "argus"]; GR = ("no letters (argus <= 0)", "between", "letters (argus >= 0.10)", "whole mask")
def shuf(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=g, device=P.device)]; return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def cellscore(M, ne):   # letter score of the 1 cm frame centred on each 256 px cell (NaN where there is no valid frame)
    T = torch.from_numpy(M).cuda(); g = torch.Generator(device="cuda"); g.manual_seed(0); S = np.full(M.shape, np.nan, np.float32)
    pr = lambda Q: float(torch.sigmoid(net(PG.soft_rank(F.adaptive_avg_pool2d(Q[None, None], 192)).view(1, 1, 192, 192))[2].float())[0, 0].flatten().topk(40).values.mean())
    for y in range(0, M.shape[0] - 1023, 256):
        for x in range(0, M.shape[1] - 1023, 256):
            if ne[y:y + 1024, x:x + 1024].mean() >= 0.9: P = T[y:y + 1024, x:x + 1024]; S[y + 384:y + 640, x + 384:x + 640] = pr(P) - pr(shuf(P, g))
    return S
DATA = {}
for w in WR:
    D = f"{R}/data/pherc1447_ymn_{w}"; (y0, x0) = json.load(open(f"{D}/maps/crop.json"))["origin"]; base = np.load(f"{D}/maps/argus.npy").astype(np.float32); h, wd = base.shape
    def crop(a, fill=0):
        out = np.full((h, wd), fill, a.dtype); s = a[y0:y0 + h, x0:x0 + wd]; out[:s.shape[0], :s.shape[1]] = s; return out
    lab = crop(np.load(f"{D}/lab96.npy").astype(np.float32)) > 0.5; msk = crop(np.load(f"{D}/mask96.npy")); ne = crop(np.load(f"{D}/valid96.npy")); S = cellscore(base, ne)
    grp = np.full((h, wd), -1, np.int8); grp[S <= 0] = 0; grp[(S > 0) & (S < 0.10)] = 1; grp[S >= 0.10] = 2
    DATA[w] = dict(D=D, lab=lab, msk=msk, grp=grp); cells = lambda k: int((grp[128::256, 128::256] == k).sum())
    print(w, "cells: no letters", cells(0), "between", cells(1), "letters", cells(2), "| mask px", int(msk.sum()), flush=True)
def sel(w, gi): d = DATA[w]; return d["msk"] if gi == 3 else d["msk"] & (d["grp"] == gi)
res = {}
for n in names:
    res[n] = {}
    for scope in WR + ("both",):
        ws = WR if scope == "both" else (scope,); r = {}
        for gi, gn in enumerate(GR):
            y = np.concatenate([DATA[w]["lab"][sel(w, gi)] for w in ws]); p = np.concatenate([np.load(f"{DATA[w]['D']}/maps/{n}.npy", mmap_mode="r")[sel(w, gi)].astype(np.float32) for w in ws])
            ok = y.any() and (~y).any(); r[gn] = dict(px=int(y.size), cm2=float(y.size * 9.216e-7), ink_share=float(y.mean()) if y.size else None, auc=float(roc_auc_score(y, p)) if ok else None, ap=float(average_precision_score(y, p)) if ok else None,
                                                     recall=float((p[y] > 0.5).mean()) if y.any() else None, false_ink=float((p[~y] > 0.5).mean()) if (~y).any() else None)
        res[n][scope] = r
    print(n, {g[:10]: (round(v["auc"], 3) if v["auc"] is not None else None) for g, v in res[n]["both"].items()}, flush=True)
json.dump(res, open(f"{R}/outputs/scorer_loss/argus1447_labels.json", "w"), indent=1)
f = lambda v, s="{:.3f}": "" if v is None else s.format(v); L = ["Refined human labels of PHerc. 1447 w058 / w060 (inside the certainty mask). Groups: 256 px cells by the baseline argus letter score of the 1 cm frame centred on them.", "", "### (1) Is there labelled ink where argus finds no letters? Baseline argus-v3 per group", "", "| Winding | Group | labelled area, cm2 | share labelled ink | argus AUC | argus AP | labelled ink above 0.5 | labelled no-ink above 0.5 |", "|---|---|---|---|---|---|---|---|"]
for scope in WR + ("both",):
    for gn in GR: v = res["argus"][scope][gn]; L.append(f"| {scope} | {gn} | {v['cm2']:.2f} | {f(v['ink_share'])} | {f(v['auc'])} | {f(v['ap'])} | {f(v['recall'])} | {f(v['false_ink'])} |")
for gn in (GR[0], GR[2], GR[3]):
    L += ["", f"### (2) Every map, both windings pooled: {gn}", "", "| Map | AUC | AP | labelled ink above 0.5 | labelled no-ink above 0.5 | AUC w058 | AUC w060 |", "|---|---|---|---|---|---|---|"]
    for n in names: v = res[n]["both"][gn]; L.append(f"| {n} | {f(v['auc'])} | {f(v['ap'])} | {f(v['recall'])} | {f(v['false_ink'])} | {f(res[n]['w058'][gn]['auc'])} | {f(res[n]['w060'][gn]['auc'])} |")
open(f"{R}/outputs/scorer_loss/argus1447_labels.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
