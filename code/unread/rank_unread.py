"""Where is writing most legible on the unread scrolls? (2026-11-20) For every segment of the scrolls that have published automated
predictions but no labels (PHerc1447, 0800, 0343, 0306B, 0211), download the published argus-v3 prediction (a few MB each), resample to
9.6 um, and score every 1 cm frame by arrangement contrast (LetterSeg, both folds; label-free). Lists the top frames and draws a contact sheet.
usage: rank_unread.py -> outputs/scorer_loss/rank_unread.json, outputs/viz/rank_unread_top.png"""
import sys, os, json, re, subprocess, numpy as np, torch, torch.nn.functional as F, cv2, tifffile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import letterseg as LSM, pages as PG
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"; d = json.load(open(f"{R}/data/oda_metadata_20261119/metadata.json"))["samples"]; OUT = f"{R}/data/unread_preds"; os.makedirs(OUT, exist_ok=True)
nets = [LSM.load(t) for t in ("foldA", "foldB")]
def shuf(P, g):
    Bk = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); Bk = Bk[torch.randperm(64, generator=g, device=P.device)]; return Bk.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def ctr(net, P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return float(torch.sigmoid(zh.float())[0, 0].flatten().topk(40).values.mean())
rows = []; maps = {}
for sid in ("PHerc1447", "PHerc0800", "PHerc0343", "PHerc0306B", "PHerc0211"):
    for gid, g in sorted(d[sid]["segments"].items()):
        ink = [x["origins"][0]["path"] for x in (g.get("data") or []) if x.get("type") == "ink-detection" and "argus-v3" in x["origins"][0]["path"]]
        if not ink: continue
        pitch = float(re.search(r"-(\d+\.\d+)um-", ink[0]).group(1)); f = f"{OUT}/{sid}_{gid}.tif"
        if not os.path.exists(f): subprocess.run([f"{R}/.venv/bin/python", "-I", f"{R}/code/fetch_parallel.py", f"{B}/{ink[0]}", f, "64", "100000"], check=True, capture_output=True)
        t = tifffile.imread(f).astype(np.float32) / 255; s = pitch / 9.6; M = cv2.resize(t, (int(round(t.shape[1] * s)), int(round(t.shape[0] * s))), interpolation=cv2.INTER_AREA); valid = cv2.resize((t > 0).astype(np.uint8), (M.shape[1], M.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        T = torch.from_numpy(M).cuda(); fr = [(y, x) for y in range(0, M.shape[0] - 1023, 256) for x in range(0, M.shape[1] - 1023, 256) if valid[y:y + 1024, x:x + 1024].mean() >= 0.9]; key = f"{sid} {g['long_id']}"; maps[key] = M
        if not fr: print(key, "no full frames"); continue
        cs = np.zeros(len(fr))
        for net in nets:
            gg = torch.Generator(device="cuda"); gg.manual_seed(0); cs += np.array([ctr(net, T[y:y + 1024, x:x + 1024]) - ctr(net, shuf(T[y:y + 1024, x:x + 1024], gg)) for y, x in fr]) / 2
        rows += [dict(seg=key, y=int(y), x=int(x), contrast=float(c)) for (y, x), c in zip(fr, cs)]
        print(f"{key[:60]:60s} {len(fr):4d} frames | mean contrast {cs.mean():+.4f} | best frame {cs.max():+.3f}", flush=True)
json.dump(rows, open(f"{R}/outputs/scorer_loss/rank_unread.json", "w"))
top = []
for r in sorted(rows, key=lambda r: -r["contrast"]):   # top frames, no two overlapping in the same segment
    if all(not (t["seg"] == r["seg"] and abs(t["y"] - r["y"]) < 1024 and abs(t["x"] - r["x"]) < 1024) for t in top): top.append(r)
    if len(top) == 12: break
fig, ax = plt.subplots(3, 4, figsize=(20, 15.6), facecolor="white")
for a, r in zip(ax.ravel(), top):
    a.imshow(maps[r["seg"]][r["y"]:r["y"] + 1024, r["x"]:r["x"] + 1024], cmap="gray", vmin=0, vmax=1); a.set_title(f"{r['seg'][:34]}\n(y {r['y']}, x {r['x']}) contrast {r['contrast']:+.3f}", fontsize=9); a.set_xticks([]); a.set_yticks([])
fig.suptitle("Unread scrolls: the twelve 1 cm frames of the published argus-v3 predictions with the highest label-free letter score", fontsize=13); fig.tight_layout(); fig.savefig(f"{R}/outputs/viz/rank_unread_top.png", dpi=80)
allc = np.array([r["contrast"] for r in rows]); print(f"{len(rows)} frames in all; mean {allc.mean():+.4f}; share above +0.05: {(allc > 0.05).mean():.3f}, above +0.10: {(allc > 0.10).mean():.3f}")
