"""Does the letter score on PHerc. 1447 suffer from letter size? (2026-11-20) The labelled letters of w058 are 4.4 mm tall (stroke 0.6 mm),
about twice the body-text size the 1 cm frame was designed for. Letter score (LetterSeg fold A / B, mean of 4 shuffles) of square frames of
several sizes, each pooled to the 1024 px the score expects, on the depth-scan maps: real = right order at the published surface;
null = wrong order at the surface, and right order at depths more than 115 um away. Frames >= 90% non-empty, stride 256.
'lettered' frames = at least 15% of the frame inside the human-labelled area.
usage: ds_framesize.py -> outputs/depthscan/framesize.md / .json"""
import sys, json, numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
R = "/home/lucaswiman/personal/scrollprize"; SC = f"{R}/data/pherc1447_scan"; O = f"{R}/outputs/depthscan"
sys.path.insert(0, f"{R}/code/unread"); import a1447_lib as LIB
off = json.load(open(f"{SC}/offsets.json")); kc = np.array(off["k_centre"]); up = np.load(f"{SC}/maps_up.npy", mmap_mode="r"); dn = np.load(f"{SC}/maps_down.npy", mmap_mode="r"); valid = np.load(f"{SC}/valid.npy"); h, w = valid.shape
msk = (np.load(f"{R}/data/pherc1447_ymn_w058/mask96.npy")[:h, :w] > 0) & valid; nets = {f: LIB.LSM.load(f) for f in ("foldA", "foldB")}; j0 = int(np.argmin(np.abs(kc + 0.5))); far = [j for j in range(len(kc)) if abs(kc[j]) > 12][::3]
def scores(M, fs, pos, net):
    T = torch.from_numpy(np.asarray(M)).cuda().float() / 255; return np.array([LIB.lscore(net, F.adaptive_avg_pool2d(T[y:y + fs, x:x + fs][None, None], 1024)[0, 0]) for y, x in pos])
res = {}; T = ["| Frame size | frames (lettered) | real: mean score A / B | null: mean +- SD (A) | real frames >= null 99th pct (A) | lettered frames: mean A, share >= null 99th pct | frame-level AUC real vs null (A / B) | lettered vs null AUC (A) |", "|---|---|---|---|---|---|---|---|"]
for fs in (768, 1024, 1536, 2048, 2560):
    pos = [(y, x) for y in range(0, h - fs + 1, 256) for x in range(0, w - fs + 1, 256) if valid[y:y + fs, x:x + fs].mean() >= 0.9]; let = np.array([msk[y:y + fs, x:x + fs].mean() >= 0.15 for y, x in pos]); r = {}
    for f, net in nets.items():
        real = scores(up[j0], fs, pos, net); null = np.concatenate([scores(dn[j0], fs, pos, net)] + [scores(up[j], fs, pos, net) for j in far[:6]]); r[f] = dict(real=real.tolist(), null_mean=float(null.mean()), null_sd=float(null.std()), null_p99=float(np.percentile(null, 99)), auc=float(roc_auc_score(np.r_[np.ones(len(real)), np.zeros(len(null))], np.r_[real, null])),
                    auc_let=float(roc_auc_score(np.r_[np.ones(int(let.sum())), np.zeros(len(null))], np.r_[real[let], null])) if let.sum() > 1 else None)
    a, b = r["foldA"], r["foldB"]; ra = np.array(a["real"]); res[fs] = dict(r, n=len(pos), n_let=int(let.sum()))
    T.append(f"| {fs} px = {fs * 9.6e-4:.1f} cm | {len(pos)} ({int(let.sum())}) | {ra.mean():+.3f} / {np.mean(b['real']):+.3f} | {a['null_mean']:+.3f} +- {a['null_sd']:.3f} | {(ra >= a['null_p99']).mean():.0%} | {ra[let].mean() if let.any() else float('nan'):+.3f}, {(ra[let] >= a['null_p99']).mean() if let.any() else float('nan'):.0%} | {a['auc']:.3f} / {b['auc']:.3f} | {'' if a['auc_let'] is None else format(a['auc_let'], '.3f')} |"); print(T[-1], flush=True)
json.dump(res, open(f"{O}/framesize.json", "w"), indent=1); open(f"{O}/framesize.md", "w").write("\n".join(T) + "\n")
