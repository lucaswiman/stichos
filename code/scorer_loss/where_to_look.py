"""Can the handwriting scorer tell a person where to look? On all nine Scroll 1 regions, the unadapted weak model's map is cut into 1 cm frames
(stride 2.5 mm; frames with empty CT dropped). Per frame: scorer values (Idea 5, current scorer) and simple baselines computed from the map
alone; truth from the standard model's map: does the frame contain text (ink share >= 5%), and how well does the weak map agree with it
(correlation at 0.1 mm blur). Writes outputs/scorer_loss/wtl/frames.json and where_to_look.md. usage: where_to_look.py"""
import sys, os, json, numpy as np, torch, cv2
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import dense_lib as DL, wtl_lib as WL
S = DL.S; W = f"{S}/wtl"; os.makedirs(W, exist_ok=True); regs = [f"r{k}" for k in range(1, 10)]
def start_map(reg):
    p = f"{W}/P0_{reg}.npy"
    if os.path.exists(p): return np.load(p).astype(np.float32)
    os.environ["A2_REGION"] = "" if reg == "r1" else reg
    for m in [m for m in sys.modules if m in ("a2_common",)]: del sys.modules[m]
    import a2_common as AC
    ct = np.load(f"{DL.pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r"); model, _ = AC.load_model(train=False); P = AC.full_map(model, AC.to_vol(np.ascontiguousarray(ct))).astype(np.float16); np.save(p, P); del model; torch.cuda.empty_cache(); return P.astype(np.float32)
fj = f"{W}/frames.json"
if os.path.exists(fj): rows = json.load(open(fj))
else:
    import holdout as Ho
    i5 = Ho.idea5_fn("idea5_linear"); cur = Ho.arm_fn("R192"); rows = []
    for reg in regs:
        P0 = start_map(reg); C = DL.canon(reg); ct = np.load(f"{DL.pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ct[::4, ::4]).max(-1) > 0
        pos = [(y, x) for y in range(0, 2049, 256) for x in range(0, 2049, 256) if ne[y // 4:(y + 1024) // 4, x // 4:(x + 1024) // 4].mean() > 0.98]
        if not pos: continue
        Cb, Pb = cv2.GaussianBlur(C, (0, 0), 10), cv2.GaussianBlur(P0, (0, 0), 10); v5 = WL.frame_values(P0, pos, i5); vc = WL.frame_values(P0, pos, cur)
        for (y, x), a, b in zip(pos, v5, vc):
            p, c = P0[y:y + 1024, x:x + 1024], C[y:y + 1024, x:x + 1024]; pi, ci = p > 0.5, c > 0.5
            rows.append(dict(reg=reg, y=y, x=x, i5=float(a), cur=float(b), map_ink=float(pi.mean()), map_std=float(p.std()), text=float(ci.mean()), agree=float(np.corrcoef(Pb[y:y + 1024, x:x + 1024].ravel()[::11], Cb[y:y + 1024, x:x + 1024].ravel()[::11])[0, 1]),
                             prec=float((pi & ci).sum() / max(pi.sum(), 1)), rec=float((pi & ci).sum() / max(ci.sum(), 1))))
        print(reg, len(pos), "frames", flush=True)
    json.dump(rows, open(fj, "w"))
A = {k: np.array([r[k] for r in rows]) for k in ("i5", "cur", "map_ink", "map_std", "text", "agree", "prec", "rec")}; rg = np.array([r["reg"] for r in rows]); istext = A["text"] >= 0.05; n = len(rows)
out = [f"{n} frames of 1 cm on nine regions (unadapted weak model's map); {int(istext.sum())} contain text (standard map ink >= 5% of the frame), {int((~istext).sum())} do not.", "",
       "| ranking of frames by | AUROC: text vs no text | Spearman with agreement, all frames | same, text frames only | mean within-region Spearman (text frames) | top 20 frames: share with text | top 20: mean agreement | top 20: share of the map's ink that is real |", "|---|---|---|---|---|---|---|---|"]
for k, name in (("i5", "Idea 5 (handwriting scorer)"), ("cur", "current scorer (R192)"), ("map_ink", "how much ink the map shows"), ("map_std", "contrast of the map")):
    s = A[k]; top = np.argsort(-s)[:20]; wr = [spearmanr(s[(rg == r) & istext], A["agree"][(rg == r) & istext])[0] for r in regs if ((rg == r) & istext).sum() >= 8]
    out.append(f"| {name} | {roc_auc_score(istext, s):.2f} | {spearmanr(s, A['agree'])[0]:+.2f} | {spearmanr(s[istext], A['agree'][istext])[0]:+.2f} | {np.mean(wr):+.2f} | {istext[top].mean():.2f} | {A['agree'][top].mean():.2f} | {A['prec'][top].mean():.2f} |")
out.append(f"| (all frames) | | | | | {istext.mean():.2f} | {A['agree'].mean():.2f} | {A['prec'].mean():.2f} |"); best = np.argsort(-A["agree"])[:20]; out.append(f"| (best possible: top 20 by agreement) | | | | | {istext[best].mean():.2f} | {A['agree'][best].mean():.2f} | {A['prec'][best].mean():.2f} |")
out += ["", "Top 20 frames by Idea 5, by region: " + ", ".join(f"{r} {int((rg[np.argsort(-A['i5'])[:20]] == r).sum())}" for r in regs), "Frames per region (with text): " + ", ".join(f"{r} {int((rg == r).sum())} ({int(((rg == r) & istext).sum())})" for r in regs)]
open(f"{S}/where_to_look.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
