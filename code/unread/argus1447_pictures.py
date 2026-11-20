"""Pictures of argus-v3 (our 128 px tile inference) on three neighbouring wraps of PHerc. 1447 (w058, w060, w062), which argus never trained
on (2026-11-20). Per wrap: raw CT, the argus map, and the argus map with each 1 cm frame's letter score (arrangement contrast, from
outputs/scorer_loss/unread_scan.jsonl, frames >= 90% non-empty, stride 128) as a colour overlay. Plus zooms of the highest- and
lowest-scoring frames with the independent tequila map and argus on depth-reversed input next to them.
usage: argus1447_pictures.py [MAPNAME=argus] [TAG=baseline]   -> outputs/viz/argus1447/<wrap>_<TAG>.png, zooms_<TAG>.png"""
import sys, os, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; V = f"{R}/outputs/viz/argus1447"; os.makedirs(V, exist_ok=True)
MAP = sys.argv[1] if len(sys.argv) > 1 else "argus"; TAG = sys.argv[2] if len(sys.argv) > 2 else "baseline"
W = {w: f"{R}/data/pherc1447_{w}" for w in ("w058", "w060", "w062")}
rows = {}
for l in open(f"{R}/outputs/scorer_loss/unread_scan.jsonl"):
    d = json.loads(l)
    if d["seg"].startswith("pherc1447_w0") and d["frames"] > 500: rows[(d["seg"][10:], d["model"])] = d   # latest run wins
def load_ct(d):
    cj = json.load(open(f"{d}/maps/crop.json")); (y0, x0), (h, w) = cj["origin"], cj["shape"]; ct = np.load(f"{d}/ct96.npy", mmap_mode="r")
    out = np.zeros((h, w), np.float32); sub = np.asarray(ct[y0:y0 + h, x0:x0 + w, 6:10]).astype(np.float32).mean(-1); out[:sub.shape[0], :sub.shape[1]] = sub
    nz = out[out > 0]; lo, hi = np.percentile(nz, [1, 99]); return np.where(out > 0, np.clip((out - lo) / (hi - lo), 0, 1), 0)
zoom = []
for w, d in W.items():
    ct = load_ct(d); M = np.load(f"{d}/maps/{MAP}.npy").astype(np.float32); r = rows[(w, MAP)]; pf = np.array(r["per_frame"]); pos = r["frame_pos"]
    heat = np.zeros_like(M); cnt = np.zeros_like(M)
    for (y, x), c in zip(pos, pf): heat[y + 384:y + 640, x + 384:x + 640] += c; cnt[y + 384:y + 640, x + 384:x + 640] += 1   # each frame's score on its central 256 px
    heat = np.where(cnt > 0, heat / np.maximum(cnt, 1), np.nan)
    s = 0.25; sm = lambda a: cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    fig, ax = plt.subplots(3, 1, figsize=(16, 3 * 16 * M.shape[0] / M.shape[1] + 1.6), facecolor="white")
    ax[0].imshow(sm(ct), cmap="gray"); ax[0].set_title(f"PHerc. 1447 wrap {w}: raw CT (middle depth planes), {M.shape[1] * 0.00096:.1f} x {M.shape[0] * 0.00096:.1f} cm", fontsize=11)
    ax[1].imshow(sm(M), cmap="gray", vmin=0, vmax=1); ax[1].set_title(f"argus-v3 map ({MAP}); letter score over the wrap {r['contrast']:+.3f} (depth-reversed control {rows[(w, 'argus_rev')]['contrast']:+.3f})", fontsize=11)
    ax[2].imshow(sm(M), cmap="gray", vmin=0, vmax=1); hm = ax[2].imshow(cv2.resize(np.nan_to_num(heat, nan=0), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), cmap="coolwarm", vmin=-0.15, vmax=0.15, alpha=np.where(np.isnan(sm(heat)), 0, 0.55))
    ax[2].set_title("letter score per 1 cm frame (red = letter-like arrangement, blue = none; uncoloured = edge / < 90% papyrus)", fontsize=11)
    for a_ in ax: a_.set_xticks([]); a_.set_yticks([])
    fig.colorbar(hm, ax=ax[2], fraction=0.015, pad=0.01); fig.tight_layout(); fig.savefig(f"{V}/{w}_{TAG}.png", dpi=80); plt.close(fig); print("wrote", f"{V}/{w}_{TAG}.png", flush=True)
    o = np.argsort(pf); zoom += [(pf[i], w, pos[i]) for i in list(o[-2:][::-1]) + list(o[len(o) // 2:len(o) // 2 + 1]) + list(o[:1])]
# zooms: per wrap, the 2 best frames, a median frame and the worst frame
cols = [(MAP, "argus-v3"), ("tequila", "tequila (independent)"), ("argus_rev", "argus-v3, depth reversed (control)")]
fig, ax = plt.subplots(len(zoom), 4, figsize=(15, 3.8 * len(zoom)), facecolor="white")
for i, (c, w, (y, x)) in enumerate(zoom):
    d = W[w]; ct = load_ct(d); ax[i, 0].imshow(ct[y:y + 1024, x:x + 1024], cmap="gray"); ax[i, 0].set_ylabel(f"{w} ({y},{x})\nletter score {c:+.3f}", fontsize=10)
    ax[i, 0].set_title("raw CT" if i == 0 else "", fontsize=10)
    for j, (n, lab) in enumerate(cols):
        ax[i, j + 1].imshow(np.load(f"{d}/maps/{n}.npy", mmap_mode="r")[y:y + 1024, x:x + 1024].astype(np.float32), cmap="gray", vmin=0, vmax=1); ax[i, j + 1].set_title(lab if i == 0 else "", fontsize=10)
    for a_ in ax[i]: a_.set_xticks([]); a_.set_yticks([])
fig.suptitle("PHerc. 1447, 1 x 1 cm frames per wrap: the two highest letter scores, a median frame, the lowest", fontsize=12); fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(f"{V}/zooms_{TAG}.png", dpi=70); plt.close(fig); print("wrote", f"{V}/zooms_{TAG}.png")
