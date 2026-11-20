"""Does the label-free letter score pick the better ink map, judged by human labels on scrolls no model here trained on? (2026-11-20)
Per labelled segment set (PHerc. 1447 w058 + w060 pooled; PHerc0841 w00) and per ink map: the letter score (arrangement contrast, mean over
1 cm frames at stride 256 that are >= 90% non-empty, both LetterSeg folds, 2 shuffles; uses no labels) next to AUC / average precision
against the labels inside the labelled mask. Then, over groups of maps: Spearman correlation of letter score with AP, and the share of
map pairs in which the higher letter score belongs to the map with the higher AP (pairs whose AP differs by < 0.01 left out).
Groups: 'models' = different published models and inference settings; '+ adapted' adds the label-free adapted argus checkpoints of
section 34 (incl. the null arm); '+ controls' adds argus on depth-reversed input.
usage: argus1447_labels_rating.py -> outputs/scorer_loss/argus1447_labels_rating.md / .json"""
import sys, os, json, itertools, numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/unread")
MODELS = ["argus256tta", "argus256", "argus", "tequila", "ink9um", "v8in", "ymnloo"]; ADAPT = [f"lr4{a}0_{s}" for a in ("reinforce", "extend", "null") for s in ("050", "100", "150")] + ["extend1_050", "reinforce1_150", "null0_050"]; CTRL = ["argus_rev"]
SETS = {"PHerc. 1447 w058 + w060": "w058=pherc1447_ymn_w058,w060=pherc1447_ymn_w060", "PHerc0841 w00": "w00=pherc0841_w00"}; out = {}; L = []
for title, segs in SETS.items():
    os.environ["LABEL_SEGS"] = segs
    for m in [k for k in sys.modules if k == "a1447_lib"]: del sys.modules[m]
    import a1447_lib as LIB
    nets = [LIB.LSM.load("foldA"), LIB.LSM.load("foldB")]; D = {w: LIB.load(w) for w in LIB.WR}; rows = {}
    for n in MODELS + ADAPT + CTRL:
        if not all(os.path.exists(f"{D[w]['D']}/maps/{n}.npy") for w in LIB.WR): continue
        sc = []; ys = []; ps = []
        for w in LIB.WR:
            d = D[w]; M = np.load(f"{d['D']}/maps/{n}.npy").astype(np.float32); T = torch.from_numpy(M).cuda(); h, wd = M.shape; ys.append(d["lab"][d["msk"]]); ps.append(M[d["msk"]])
            sc += [np.mean([LIB.lscore(net, T[y:y + 1024, x:x + 1024], 2) for net in nets]) for y in range(0, h - 1023, 256) for x in range(0, wd - 1023, 256) if d["ne"][y:y + 1024, x:x + 1024].mean() >= 0.9]
        y = np.concatenate(ys); p = np.concatenate(ps); rows[n] = dict(score=float(np.mean(sc)), frames=len(sc), auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)), kind="models" if n in MODELS else "adapted" if n in ADAPT else "controls")
        print(title, n, rows[n], flush=True)
    def stats(names):
        s = np.array([rows[n]["score"] for n in names]); a = np.array([rows[n]["ap"] for n in names]); pairs = [(i, j) for i, j in itertools.combinations(range(len(names)), 2) if abs(a[i] - a[j]) >= 0.01]
        return dict(n=len(names), spearman=float(spearmanr(s, a)[0]) if len(names) > 2 else None, pairs=len(pairs), pairs_right=float(np.mean([(s[i] > s[j]) == (a[i] > a[j]) for i, j in pairs])) if pairs else None)
    g1 = [n for n in rows if rows[n]["kind"] == "models"]; g2 = g1 + [n for n in rows if rows[n]["kind"] == "adapted"]; g3 = g2 + [n for n in rows if rows[n]["kind"] == "controls"]
    st = {"models": stats(g1), "+ adapted": stats(g2), "+ controls": stats(g3)}; out[title] = dict(maps=rows, stats=st)
    L += [f"### {title}", "", "| Map | kind | letter score (no labels) | AUC | AP |", "|---|---|---|---|---|"] + [f"| {n} | {r['kind']} | {r['score']:+.4f} | {r['auc']:.3f} | {r['ap']:.3f} |" for n, r in sorted(rows.items(), key=lambda kv: -kv[1]["ap"])]
    L += ["", "| Maps compared | n | Spearman, letter score vs AP | pairs (AP apart >= 0.01) | pairs where the higher letter score is the higher AP |", "|---|---|---|---|---|"] + [f"| {k} | {v['n']} | " + ("" if v["spearman"] is None else f"{v['spearman']:+.2f}") + f" | {v['pairs']} | " + ("" if v["pairs_right"] is None else f"{v['pairs_right']:.0%}") + " |" for k, v in st.items()] + [""]
json.dump(out, open(f"{R}/outputs/scorer_loss/argus1447_labels_rating.json", "w"), indent=1); open(f"{R}/outputs/scorer_loss/argus1447_labels_rating.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
