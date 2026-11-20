"""Pictures of the cross-model reading on the unread segments (2026-11-20), from outputs/letters_truth/xmodel_unread.json.
Per segment: the two 1.5 x 1 cm windows (non-overlapping) holding the most letters on which both independent models (tequila, ink9um)
name the same letter as argus. Panels: raw CT (middle planes), published argus map with LetterSeg's letters (green = both independent
models agree, yellow = one, red = neither), tequila map. Everything in the reading view (turned / mirrored as chosen label-free).
Also a tentative line-by-line transcription of each window (letters grouped into lines by height; agreed letters in capitals of the
chosen class, others as '·' with the argus guess in brackets).
usage: xmodel_pictures.py  -> outputs/viz/xmodel/<segment>.png, outputs/letters_truth/xmodel_transcripts.md"""
import sys, os, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/letters_truth"; V = f"{R}/outputs/viz/xmodel"; os.makedirs(V, exist_ok=True)
sys.path.insert(0, f"{R}/code/letters_truth")
SEGS = dict(pherc0211=f"{R}/data/pherc0211_lines123", pherc0343=f"{R}/data/pherc0343_w047", pherc1447=f"{R}/data/pherc1447_0702")
def view(M, k): M = M[:, ::-1] if k >= 4 else M; return np.ascontiguousarray(np.rot90(M, k % 4))
res = json.load(open(f"{O}/xmodel_unread.json")); WH, WW = 1024, 1536; T = ["# Tentative cross-model readings of unread segments (LetterSeg on three ink models' maps)", ""]
for seg, d in SEGS.items():
    r = res[seg]; k = r["view"]; cj = json.load(open(f"{d}/maps/crop.json")); y0, x0 = cj["origin"]; Hs, Ws = cj["shape"]
    ct = np.load(f"{d}/ct96.npy", mmap_mode="r"); ctm = np.zeros((Hs, Ws), np.float32); sub = np.asarray(ct[y0:y0 + Hs, x0:x0 + Ws, 6:10]).astype(np.float32).mean(-1); ctm[:sub.shape[0], :sub.shape[1]] = sub
    ctm = view(ctm, k); A = view(np.load(f"{d}/maps/pub_argus.npy").astype(np.float32), k); Tq = view(np.load(f"{d}/maps/tequila.npy").astype(np.float32), k); H, W = A.shape
    L = r["letters"]; nag = np.array([(l["tequila"] == l["pub_argus"]) + (l["ink9um"] == l["pub_argus"]) for l in L]); ly = np.array([l["y"] for l in L]); lx = np.array([l["x"] for l in L])
    cands = sorted(((int(((ly >= y) & (ly < y + WH) & (lx >= x) & (lx < x + WW) & (nag == 2)).sum()), y, x) for y in range(0, max(H - WH, 0) + 1, 128) for x in range(0, max(W - WW, 0) + 1, 128)), reverse=True); wins = []
    for c, y, x in cands:
        if all(abs(y - yy) >= WH or abs(x - xx) >= WW for _, yy, xx in wins): wins.append((c, y, x))
        if len(wins) == 2: break
    fig, ax = plt.subplots(len(wins), 3, figsize=(21, 4.9 * len(wins)), facecolor="white", squeeze=False)
    for i, (c, y, x) in enumerate(wins):
        sl = (slice(y, y + WH), slice(x, x + WW)); cm = ctm[sl]; nz = cm[cm > 0]; lo, hi = np.percentile(nz, [1, 99]) if nz.size else (0, 1)
        ax[i, 0].imshow(np.clip((cm - lo) / max(hi - lo, 1e-6), 0, 1), cmap="gray"); ax[i, 0].set_title(f"raw CT, window {i + 1}", fontsize=10)
        ax[i, 1].imshow(A[sl], cmap="gray", vmin=0, vmax=1); ax[i, 1].set_title(f"published argus-v3 map + LetterSeg letters ({c} agreed by both independent models)", fontsize=10)
        ax[i, 2].imshow(Tq[sl], cmap="gray", vmin=0, vmax=1); ax[i, 2].set_title("tequila map (independent of these scrolls)", fontsize=10)
        inw = [j for j in range(len(L)) if y <= ly[j] < y + WH and x <= lx[j] < x + WW]
        for j in inw: ax[i, 1].text(lx[j] - x, ly[j] - y, L[j]["pub_argus"], color=["red", "gold", "lime"][nag[j]], fontsize=15, ha="center", va="center", fontweight="bold")
        for a_ in ax[i]: a_.set_xticks([]); a_.set_yticks([])
        # lines: sort by y, split where the gap exceeds 150 px (~1.4 mm)
        inw.sort(key=lambda j: ly[j]); lines = []
        for j in inw:
            if lines and ly[j] - np.mean([ly[q] for q in lines[-1]]) < 150: lines[-1].append(j)
            else: lines.append([j])
        T += [f"## {seg}, window {i + 1} (view {k}, rows {y}-{y + WH}, cols {x}-{x + WW} of the turned map)", "", "```"]
        for ln in lines:
            ln.sort(key=lambda j: lx[j]); T.append(" ".join(L[j]["pub_argus"] if nag[j] == 2 else (L[j]["pub_argus"].lower() if nag[j] == 1 else "·") for j in ln))
        T += ["```", ""]
    fig.suptitle(f"{seg}: letters named by LetterSeg on the published argus map; colour = how many independent models' maps give the same letter there (green 2, yellow 1, red 0). View {k} (label-free orientation).", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{V}/{seg}.png", dpi=90); plt.close(fig); print("wrote", f"{V}/{seg}.png")
T += ["Capitals = argus, tequila and ink9um maps give the same letter; lower case = argus and one of them; '·' = no independent support."]
open(f"{O}/xmodel_transcripts.md", "w").write("\n".join(T) + "\n"); print("\n".join(T))
