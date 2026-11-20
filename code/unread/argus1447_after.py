"""Before/after pictures for the argus-v3 adaptation on PHerc. 1447 (2026-11-20), held-out wrap w062. Rows: the 2 'no letters' frames (baseline
argus letter score <= 0, fold A) where the adapted model gained most letter score (fold B), one median-gain 'no letters' frame, and the 2
frames with the highest baseline score. Columns: raw CT, baseline argus, tequila (independent model), adapted models, the null model (trained
on depth-reversed CT, so it cannot have learned ink), and an adapted model run on depth-reversed input (letters there are invented).
Each map panel is titled with its fold-B letter score for that frame.
usage: argus1447_after.py [TREATED=extend1_050]  -> outputs/viz/argus1447/after_w062.png"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; D = f"{R}/data/pherc1447_w062/maps"; V = f"{R}/outputs/viz/argus1447"
for p in ("code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import letterseg as LSM, pages as PG
TR = sys.argv[1] if len(sys.argv) > 1 else "extend1_050"
nA, nB = LSM.load("foldA"), LSM.load("foldB")
def ld(n): return np.load(f"{D}/{n}.npy").astype(np.float32)
base = ld("argus"); H, W = base.shape; (y0, x0) = json.load(open(f"{D}/crop.json"))["origin"]
ct = np.load(f"{R}/data/pherc1447_w062/ct96.npy", mmap_mode="r"); ne = np.zeros((H, W), bool); sub = np.asarray(ct[y0:y0 + H, x0:x0 + W, 7]) > 0; ne[:sub.shape[0], :sub.shape[1]] = sub
frames = [(y, x) for y in range(0, H - 1023, 256) for x in range(0, W - 1023, 256) if ne[y:y + 1024, x:x + 1024].mean() >= 0.9]
def shuf(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=g, device=P.device)]
    return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def contrast(M, net, fr):
    T = torch.from_numpy(M).cuda(); g = torch.Generator(device="cuda"); g.manual_seed(0); c = []
    pr = lambda Q: float(torch.sigmoid(net(PG.soft_rank(F.adaptive_avg_pool2d(Q[None, None], 192)).view(1, 1, 192, 192))[2].float())[0, 0].flatten().topk(40).values.mean())
    for y, x in fr: P = T[y:y + 1024, x:x + 1024]; c.append(pr(P) - pr(shuf(P, g)))
    return np.array(c)
cA = contrast(base, nA, frames); bB = contrast(base, nB, frames); tB = contrast(ld(TR), nB, frames)
nol = np.where(cA <= 0)[0]; gain = tB[nol] - bB[nol]; o = nol[np.argsort(gain)]
rows = [o[-1], o[-2], o[len(o) // 2]] + list(np.argsort(cA)[-2:][::-1]); lab = ["no letters: largest gain", "no letters: 2nd largest gain", "no letters: median gain", "baseline letters: best", "baseline letters: 2nd"]
tr150 = TR.split("_")[0] + "_150"
cols = [("argus", "baseline argus-v3"), ("tequila", "tequila (independent)"), (TR, f"adapted {TR}"), ("reinforce1_150", "adapted reinforce1_150"), ("null0_050", "null0_050 (trained on reversed CT)"), (tr150 + "_rev", f"{tr150} on depth-reversed input")]
def ctimg(y, x):
    a = np.zeros((1024, 1024), np.float32); s = np.asarray(ct[y0 + y:y0 + y + 1024, x0 + x:x0 + x + 1024, 6:10]).astype(np.float32).mean(-1); a[:s.shape[0], :s.shape[1]] = s
    nz = a[a > 0]; lo, hi = np.percentile(nz, [1, 99]) if nz.size else (0, 1); return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
fig, ax = plt.subplots(len(rows), len(cols) + 1, figsize=(2.9 * (len(cols) + 1), 3.2 * len(rows)), facecolor="white")
for i, fi in enumerate(rows):
    y, x = frames[fi]; ax[i, 0].imshow(ctimg(y, x), cmap="gray"); ax[i, 0].set_ylabel(f"{lab[i]}\n({y},{x})", fontsize=9); ax[i, 0].set_title("raw CT", fontsize=9)
    for j, (n, t) in enumerate(cols):
        M = ld(n); s = contrast(M, nB, [(y, x)])[0]; ax[i, j + 1].imshow(M[y:y + 1024, x:x + 1024], cmap="gray", vmin=0, vmax=1)
        ax[i, j + 1].set_title(f"{t}\nletter score {s:+.3f}", fontsize=8.5)
    for a_ in ax[i]: a_.set_xticks([]); a_.set_yticks([])
fig.suptitle("PHerc. 1447 wrap w062 (held out), 1 x 1 cm frames: argus-v3 before and after label-free adaptation, with controls (letter score = LetterSeg fold B, never used in training)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); os.makedirs(V, exist_ok=True); fig.savefig(f"{V}/after_w062.png", dpi=65); print("wrote", f"{V}/after_w062.png")
print("no-letter frames: mean gain", float(gain.mean()), "share gaining > 0.05", float((gain > 0.05).mean()))
