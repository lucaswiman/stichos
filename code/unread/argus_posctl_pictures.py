"""Picture for the positive control of section 34 (2026-11-20), held-out wrap w062. Rows: the 3 frames (1 cm, stride 256) with the highest
letter score on the ORIGINAL argus map (LetterSeg fold A) and the median frame among those >= 0.10. Columns: raw CT, original argus (answer
key), tequila (independent), the handicapped start, then each arm at STEP (tracing 'extend' and 'reinforce', null = trained on depth-reversed
CT, ceiling = trained on the original map as labels). Each map panel is titled with its fold-B letter score and its stroke agreement with the
original map (correlation after removing scales > sigma 40 px) in that frame.
usage: argus_posctl_pictures.py [STEP=150]  -> outputs/viz/argus1447/posctl_w062.png"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; D = f"{R}/data/pherc1447_w062/maps"; V = f"{R}/outputs/viz/argus1447"; ST = sys.argv[1] if len(sys.argv) > 1 else "150"
for p in ("code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import letterseg as LSM, pages as PG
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
hp = lambda M: M - cv2.GaussianBlur(M, (0, 0), 40); hb = hp(base)
cA = contrast(base, nA, frames); o = np.argsort(cA)[::-1]; let = [i for i in o if cA[i] >= 0.10]; rows = list(o[:3]) + [let[len(let) // 2]]; lab = ["original letters: best", "2nd", "3rd", "median of frames >= 0.10"]
cols = [("argus", "original argus-v3 (answer key)"), ("tequila", "tequila (independent)"), ("pchc", "handicapped start")] + [(f"pc{a}_{ST}", t) for a, t in (("extend", "tracing, extend"), ("reinforce", "tracing, reinforce"), ("null", "null (reversed CT)"), ("ceiling", "ceiling (original map as labels)")) if os.path.exists(f"{D}/pc{a}_{ST}.npy")]
def ctimg(y, x):
    a = np.zeros((1024, 1024), np.float32); s = np.asarray(ct[y0 + y:y0 + y + 1024, x0 + x:x0 + x + 1024, 6:10]).astype(np.float32).mean(-1); a[:s.shape[0], :s.shape[1]] = s
    nz = a[a > 0]; lo, hi = np.percentile(nz, [1, 99]) if nz.size else (0, 1); return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
MS = {n: ld(n) for n, _ in cols}; HS = {n: hp(m) for n, m in MS.items()}
fig, ax = plt.subplots(len(rows), len(cols) + 1, figsize=(2.9 * (len(cols) + 1), 3.2 * len(rows)), facecolor="white")
for i, fi in enumerate(rows):
    y, x = frames[fi]; ax[i, 0].imshow(ctimg(y, x), cmap="gray"); ax[i, 0].set_ylabel(f"{lab[i]}\n({y},{x})", fontsize=9); ax[i, 0].set_title("raw CT", fontsize=9)
    for j, (n, t) in enumerate(cols):
        s = contrast(MS[n], nB, [(y, x)])[0]; ag = float(np.corrcoef(HS[n][y:y + 1024:2, x:x + 1024:2].ravel(), hb[y:y + 1024:2, x:x + 1024:2].ravel())[0, 1])
        ax[i, j + 1].imshow(MS[n][y:y + 1024, x:x + 1024], cmap="gray", vmin=0, vmax=1); ax[i, j + 1].set_title(f"{t}\nletter score {s:+.3f}" + ("" if n == "argus" else f", agreement {ag:.2f}"), fontsize=8.5)
    for a_ in ax[i]: a_.set_xticks([]); a_.set_yticks([])
fig.suptitle(f"Positive control, PHerc. 1447 wrap w062 (held out), 1 x 1 cm frames: handicapped argus-v3 after {ST} steps of adaptation on wrap w058 (letter score = LetterSeg fold B; agreement = with the original map)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); os.makedirs(V, exist_ok=True); fig.savefig(f"{V}/posctl_w062.png", dpi=65); print("wrote", f"{V}/posctl_w062.png")
