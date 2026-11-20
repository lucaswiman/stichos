"""Control for the tracing-vs-labels result (PHerc. 1447 w058 + w060, EVALUATION ONLY; 2026-11-20): LetterSeg does not see the map but each
1 cm frame pooled to 192 px and soft-ranked. Apply that input transform alone (frames at stride 512 averaged, as the tracing) and score it
against the labels: AUC / average precision over the whole mask, the cells with no letters (argus <= 0) and the cells with letters.
What the tracing gains over this is the letter model's own contribution. Needs the *_trace<A|B>.npy maps of argus1447_labels_trace.py.
usage: argus1447_labels_rankctl.py [MAP ...=argus ymnloo v8in tequila] -> outputs/scorer_loss/argus1447_labels_rankctl.json / .md"""
import sys, json, numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/unread"); import a1447_lib as LIB
PG = LIB.PG; MAPS = sys.argv[1:] or ["argus", "ymnloo", "v8in", "tequila"]
@torch.no_grad()
def rank_map(M, pool=192):
    T = torch.from_numpy(M).cuda(); h, w = M.shape; acc = torch.zeros(h, w, device="cuda"); cnt = torch.zeros(h, w, device="cuda")
    ys = sorted(set(list(range(0, h - 1023, 512)) + [h - 1024])); xs = sorted(set(list(range(0, w - 1023, 512)) + [w - 1024]))
    for y in ys:
        for x in xs:
            q = PG.soft_rank(F.adaptive_avg_pool2d(T[y:y + 1024, x:x + 1024][None, None], pool)).view(1, 1, pool, pool).float()
            acc[y:y + 1024, x:x + 1024] += F.interpolate(q, size=1024, mode="bilinear", align_corners=False)[0, 0]; cnt[y:y + 1024, x:x + 1024] += 1
    return (acc / cnt).cpu().numpy()
D = {w: LIB.load(w) for w in LIB.WR}; out = {}; L = ["| Map | whole mask, AUC / AP | cells with no letters | cells with letters |", "|---|---|---|---|"]
for n in MAPS:
    V = {"raw": {}, "per-frame rank only (no letter model)": {}, "traced fold A": {}, "traced fold B": {}}
    for w in LIB.WR:
        M = np.load(f"{D[w]['D']}/maps/{n}.npy").astype(np.float32); V["raw"][w] = M; V["per-frame rank only (no letter model)"][w] = rank_map(M)
        for f in "AB": V[f"traced fold {f}"][w] = np.load(f"{D[w]['D']}/maps/{n}_trace{f}.npy").astype(np.float32)
    for k, v in V.items():
        r = []
        for gi in (3, 0, 2):
            y = np.concatenate([D[w]["lab"][D[w]["sel"][gi]] for w in LIB.WR]); p = np.concatenate([v[w][D[w]["sel"][gi]] for w in LIB.WR]); r.append((float(roc_auc_score(y, p)), float(average_precision_score(y, p))))
        out[f"{n}, {k}"] = r; L.append(f"| {n}, {k} | " + " | ".join(f"{a:.3f} / {b:.3f}" for a, b in r) + " |"); print(L[-1], flush=True)
json.dump(out, open(f"{R}/outputs/scorer_loss/argus1447_labels_rankctl.json", "w"), indent=1); open(f"{R}/outputs/scorer_loss/argus1447_labels_rankctl.md", "w").write("\n".join(L) + "\n")
