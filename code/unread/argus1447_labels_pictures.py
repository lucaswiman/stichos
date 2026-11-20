"""Picture: labelled ink where argus-v3 finds no letters (PHerc. 1447, refined labels of YoussefMoNader, EVALUATION ONLY; 2026-11-20).
Rows: per winding (w060, w058), the 1 cm frames (stride 256, >= 90% non-empty) with baseline argus letter score <= 0 (LetterSeg fold A) that
hold the most labelled ink, at least 768 px apart. Columns: raw CT, the labels (white = ink, black = confirmed no ink, grey = outside the
certainty mask: unknown), baseline argus, LetterSeg's tracing of that map (argus1447_labels_trace.py), tequila, adapted argus (lr 1e-4, extend, step 50), null model (same, trained on depth-reversed CT).
Panel titles: AUC against the labels inside the mask for that frame; the label panel gives the labelled share of the frame.
usage: argus1447_labels_pictures.py [ROWS_PER_WINDING=3]  -> outputs/viz/argus1447/labels_noletters.png"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; V = f"{R}/outputs/viz/argus1447"; NR = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for p in ("code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import letterseg as LSM, pages as PG
net = LSM.load("foldA"); cols = [("argus", "baseline argus-v3"), ("argus_traceA", "argus traced by the handwriting model"), ("tequila", "tequila (independent)"), ("lr4extend0_050", "adapted argus (tracing, step 50)"), ("lr4null0_050", "null (trained on reversed CT)")]
sys.path.insert(0, f"{R}/code/unread"); import a1447_lib as LIB
score = lambda P: LIB.lscore(net, P)
rows = []
for w in ("w060", "w058"):
    D = f"{R}/data/pherc1447_ymn_{w}"; (y0, x0) = json.load(open(f"{D}/maps/crop.json"))["origin"]; M = {n: np.load(f"{D}/maps/{n}.npy").astype(np.float32) for n, _ in cols}; h, wd = M["argus"].shape
    def crop(a):
        out = np.zeros((h, wd), a.dtype); s = a[y0:y0 + h, x0:x0 + wd]; out[:s.shape[0], :s.shape[1]] = s; return out
    lab = crop(np.load(f"{D}/lab96.npy").astype(np.float32)) > 0.5; msk = crop(np.load(f"{D}/mask96.npy")); ne = crop(np.load(f"{D}/valid96.npy")); ct = np.load(f"{D}/ct96.npy", mmap_mode="r"); T = torch.from_numpy(M["argus"]).cuda()
    cand = []
    for y in range(0, h - 1023, 256):
        for x in range(0, wd - 1023, 256):
            if ne[y:y + 1024, x:x + 1024].mean() >= 0.9:
                s = score(T[y:y + 1024, x:x + 1024])
                if s <= 0: cand.append((int((lab & msk)[y:y + 1024, x:x + 1024].sum()), s, y, x))
    pick = []
    for c in sorted(cand, reverse=True):
        if all(abs(c[2] - p[2]) >= 768 or abs(c[3] - p[3]) >= 768 for p in pick): pick.append(c)
        if len(pick) == NR: break
    for n_ink, s, y, x in pick:
        sl = (slice(y, y + 1024), slice(x, x + 1024)); k = msk[sl]; yv = lab[sl][k]; c = np.asarray(ct[y0 + y:y0 + y + 1024, x0 + x:x0 + x + 1024, 6:10]).astype(np.float32).mean(-1); nz = c[c > 0]; lo, hi = np.percentile(nz, [1, 99])
        li = np.full((1024, 1024), 0.5, np.float32); li[k] = 0; li[k & lab[sl]] = 1
        rows.append(dict(w=w, y=y, x=x, s=s, ct=np.clip((c - lo) / (hi - lo + 1e-6), 0, 1), li=li, cov=float(k.mean()), ink=float(yv.mean()), maps={n: M[n][sl] for n, _ in cols}, auc={n: float(roc_auc_score(yv, M[n][sl][k])) for n, _ in cols}))
fig, ax = plt.subplots(len(rows), len(cols) + 2, figsize=(2.9 * (len(cols) + 2), 3.2 * len(rows)), facecolor="white")
for i, r in enumerate(rows):
    ax[i, 0].imshow(r["ct"], cmap="gray"); ax[i, 0].set_title("raw CT", fontsize=9); ax[i, 0].set_ylabel(f"{r['w']} ({r['y']},{r['x']})\nargus letter score {r['s']:+.3f}", fontsize=9)
    ax[i, 1].imshow(r["li"], cmap="gray", vmin=0, vmax=1); ax[i, 1].set_title(f"human labels: {r['cov']:.0%} of frame labelled,\n{r['ink']:.0%} of that ink (grey = unknown)", fontsize=8.5)
    for j, (n, t) in enumerate(cols): ax[i, j + 2].imshow(r["maps"][n], cmap="gray", vmin=0, vmax=1); ax[i, j + 2].set_title(f"{t}\nAUC vs labels {r['auc'][n]:.3f}", fontsize=8.5)
    for a_ in ax[i]: a_.set_xticks([]); a_.set_yticks([])
fig.suptitle("PHerc. 1447, 1 x 1 cm frames where argus-v3 finds no letters (letter score <= 0) but the human labels mark ink", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); os.makedirs(V, exist_ok=True); fig.savefig(f"{V}/labels_noletters.png", dpi=65); print("wrote", f"{V}/labels_noletters.png")
for r in rows: print(r["w"], r["y"], r["x"], "score %+.3f" % r["s"], "labelled %.2f ink %.2f" % (r["cov"], r["ink"]), {n: round(v, 3) for n, v in r["auc"].items()})
