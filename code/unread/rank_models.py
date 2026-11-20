"""Do independent published models agree on where writing is on the unread scrolls? (2026-11-20)
For every segment of PHerc1447, 0800, 0343, 0306B, 0211 the bucket holds three automated predictions: argus-v3 and reader-v3 (384 px tiles,
large enough to hold a whole letter) and ink9um-hybrid3d2d-s43 (128 px tiles = 1.1-1.2 mm, smaller than a letter, so it cannot draw one).
Each map is resampled to 9.6 um and every 1 cm frame scored by arrangement contrast (LetterSeg, both folds; label-free) on the same frames.
Also, per frame, the stroke-level agreement between two models: correlation of the maps after removing everything coarser than ~0.4 mm
(Gaussian sigma 40 px), with the same number for one map shifted by 128 px as the chance level.
usage: rank_models.py -> outputs/scorer_loss/rank_models.json (per frame), maps in data/unread_preds/maps96/"""
import sys, os, json, re, subprocess, numpy as np, torch, torch.nn.functional as F, cv2, tifffile
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import letterseg as LSM, pages as PG
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"; d = json.load(open(f"{R}/data/oda_metadata_20261119/metadata.json"))["samples"]
OUT = f"{R}/data/unread_preds"; os.makedirs(f"{OUT}/maps96", exist_ok=True); MODELS = {"argus": "argus-v3", "reader": "reader-v3", "ink9um128": "ink9um-hybrid3d2d"}
nets = [LSM.load(t) for t in ("foldA", "foldB")]
def shuf(P, g):
    Bk = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); Bk = Bk[torch.randperm(64, generator=g, device=P.device)]; return Bk.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def ctr(net, P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return float(torch.sigmoid(zh.float())[0, 0].flatten().topk(40).values.mean())
def contrast(M, fr):
    T = torch.from_numpy(M).cuda(); cs = np.zeros(len(fr))
    for net in nets:
        gg = torch.Generator(device="cuda"); gg.manual_seed(0); cs += np.array([ctr(net, T[y:y + 1024, x:x + 1024]) - ctr(net, shuf(T[y:y + 1024, x:x + 1024], gg)) for y, x in fr]) / 2
    return cs
def hp(M): return M - cv2.GaussianBlur(M, (0, 0), 40)
def cc(a, b): return float(np.corrcoef(a.ravel()[::3], b.ravel()[::3])[0, 1])
rows = []
for sid in ("PHerc1447", "PHerc0800", "PHerc0343", "PHerc0306B", "PHerc0211"):
    for gid, g in sorted(d[sid]["segments"].items()):
        maps = {}
        for m, pat in MODELS.items():
            ink = [x["origins"][0]["path"] for x in (g.get("data") or []) if x.get("type") == "ink-detection" and pat in x["origins"][0]["path"]]
            pitch = float(re.search(r"-(\d+\.\d+)um-", ink[0]).group(1)); f = f"{OUT}/{sid}_{gid}.tif" if m == "argus" else f"{OUT}/{sid}_{gid}_{m}.tif"
            if not os.path.exists(f): subprocess.run([f"{R}/.venv/bin/python", "-I", f"{R}/code/fetch_parallel.py", f"{B}/{ink[0]}", f, "64", "100000"], check=True, capture_output=True)
            t = tifffile.imread(f).astype(np.float32); t = t / (255 if t.max() <= 255 else 65535); s = pitch / 9.6; maps[m] = cv2.resize(t, (int(round(t.shape[1] * s)), int(round(t.shape[0] * s))), interpolation=cv2.INTER_AREA)
            np.save(f"{OUT}/maps96/{sid}_{gid}_{m}.npy", maps[m].astype(np.float16))
        h = min(M.shape[0] for M in maps.values()); w = min(M.shape[1] for M in maps.values()); maps = {m: np.ascontiguousarray(M[:h, :w]) for m, M in maps.items()}
        valid = np.all([M > 0 for M in maps.values()], 0) | (maps["argus"] > 0)
        fr = [(y, x) for y in range(0, h - 1023, 256) for x in range(0, w - 1023, 256) if valid[y:y + 1024, x:x + 1024].mean() >= 0.9]; key = f"{sid} {g['long_id']}"
        if not fr: print(key, "no full frames"); continue
        C = {m: contrast(M, fr) for m, M in maps.items()}; H = {m: hp(M) for m, M in maps.items()}
        for i, (y, x) in enumerate(fr):
            sl = (slice(y, y + 1024), slice(x, x + 1024)); r = dict(seg=key, y=int(y), x=int(x), **{f"c_{m}": float(C[m][i]) for m in maps}, **{f"mean_{m}": float(maps[m][sl].mean()) for m in maps})
            for a, b in (("argus", "ink9um128"), ("argus", "reader"), ("reader", "ink9um128")):
                r[f"hp_{a}_{b}"] = cc(H[a][sl], H[b][sl]); r[f"hp_{a}_{b}_shift"] = cc(H[a][sl], np.roll(H[b], 128, 1)[sl])
            rows.append(r)
        print(f"{key[:52]:52s} {len(fr):4d} fr | contrast " + " ".join(f"{m} {C[m].mean():+.3f}" for m in maps) + " | stroke agreement argus~ink9um128 %.3f (shifted %.3f), argus~reader %.3f" % tuple(np.mean([r[k] for r in rows[-len(fr):]]) for k in ("hp_argus_ink9um128", "hp_argus_ink9um128_shift", "hp_argus_reader")), flush=True)
        json.dump(rows, open(f"{R}/outputs/scorer_loss/rank_models.json", "w"))
