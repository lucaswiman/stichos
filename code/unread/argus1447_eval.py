"""Judge the adapted argus-v3 models on the held-out PHerc. 1447 wrap w062 (2026-11-20). Maps from unread_scan.py in data/pherc1447_w062/maps.
Frames: 1 cm, stride 256, >= 90% non-empty. Frame sets fixed by the BASELINE argus map only, scored with fold A (judging uses fold B): 'no letters' = baseline letter score <= 0,
'letters' = baseline >= 0.10, 'all'. Per map and set: letter score (arrangement contrast) with LetterSeg fold A (the fold that traced during
training) and fold B (never used in training: the cleaner judge); for step-150 maps also on depth-reversed input (must stay low: letters
found there are invented); stroke agreement (correlation after removing everything coarser than sigma 40 px) with the two independent
models' maps (tequila, ink9um) and with the baseline argus map; share of the map above 0.5.
usage: [EVAL_OUT=argus1447_eval] argus1447_eval.py NAME [NAME ...]   (baseline 'argus' / 'argus_rev' always included) -> outputs/scorer_loss/<EVAL_OUT>.md / .json"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"; D = f"{R}/data/pherc1447_w062/maps"; EO = os.environ.get("EVAL_OUT", "argus1447_eval")
for p in ("code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import letterseg as LSM, pages as PG
nets = [LSM.load(t) for t in ("foldA", "foldB")]
def ld(n): return np.load(f"{D}/{n}.npy").astype(np.float32)
base = ld("argus"); H, W = base.shape; cj = json.load(open(f"{D}/crop.json")); (y0, x0) = cj["origin"]
ct = np.load(f"{R}/data/pherc1447_w062/ct96.npy", mmap_mode="r"); ne = np.zeros((H, W), bool); sub = np.asarray(ct[y0:y0 + H, x0:x0 + W, 7]) > 0; ne[:sub.shape[0], :sub.shape[1]] = sub
frames = [(y, x) for y in range(0, H - 1023, 256) for x in range(0, W - 1023, 256) if ne[y:y + 1024, x:x + 1024].mean() >= 0.9]
def shuf(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=g, device=P.device)]
    return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def contrast(M):
    T = torch.from_numpy(M).cuda(); out = []
    for net in nets:
        g = torch.Generator(device="cuda"); g.manual_seed(0); c = []
        for y, x in frames:
            P = T[y:y + 1024, x:x + 1024]; pr = lambda Q: float(torch.sigmoid(net(PG.soft_rank(F.adaptive_avg_pool2d(Q[None, None], 192)).view(1, 1, 192, 192))[2].float())[0, 0].flatten().topk(40).values.mean())
            c.append(pr(P) - pr(shuf(P, g)))
        out.append(np.array(c))
    return out   # [fold A per frame, fold B per frame]
def hp(M): return M - cv2.GaussianBlur(M, (0, 0), 40)
def agree(A, B): return np.array([float(np.corrcoef(A[y:y + 1024:2, x:x + 1024:2].ravel(), B[y:y + 1024:2, x:x + 1024:2].ravel())[0, 1]) for y, x in frames])
REF = {n: hp(ld(n)) for n in ("tequila", "ink9um")}; REF["baseline argus"] = hp(base)
cb = contrast(base); cbm = cb[0]; SETS = {"no letters (baseline <= 0)": cbm <= 0, "letters (baseline >= 0.10)": cbm >= 0.10, "all": np.ones(len(frames), bool)}
names = ["argus"] + sys.argv[1:]; res = {}
for n in names:
    M = ld(n); c = contrast(M) if n != "argus" else cb; hm = hp(M); r = dict(fold_A={}, fold_B={}, rev_B={}, ink={}, **{f"agree_{k}": {} for k in REF})
    revn = "argus_rev" if n == "argus" else (n + "_rev" if os.path.exists(f"{D}/{n}_rev.npy") else None); cr = contrast(ld(revn)) if revn else None
    ag = {k: agree(hm, v) for k, v in REF.items() if not (n == "argus" and k == "baseline argus")}
    for sn, m in SETS.items():
        r["fold_A"][sn] = float(c[0][m].mean()); r["fold_B"][sn] = float(c[1][m].mean()); r["rev_B"][sn] = float(cr[1][m].mean()) if cr is not None else None
        r["ink"][sn] = float(np.mean([(M[y:y + 1024, x:x + 1024] > 0.5).mean() for (y, x), k in zip(frames, m) if k]))
        for k, v in ag.items(): r[f"agree_{k}"][sn] = float(np.nanmean(v[m]))
    res[n] = r; print(n, {k: {s[:9]: (round(v_, 3) if v_ is not None else None) for s, v_ in v.items()} for k, v in r.items()}, flush=True)
json.dump(dict(frames=len(frames), set_sizes={k: int(v.sum()) for k, v in SETS.items()}, results=res), open(f"{R}/outputs/scorer_loss/{EO}.json", "w"), indent=1)
L = [f"Held-out wrap w062 of PHerc. 1447: {len(frames)} frames of 1 cm (stride 256). Sets by the baseline argus letter score: " + ", ".join(f"{k} {int(v.sum())}" for k, v in SETS.items()), ""]
for sn in SETS:
    L += [f"### {sn}", "", "| Map | letter score, fold B (never trained with) | fold A | fold B on depth-reversed input | agreement with tequila | with ink9um | with baseline argus | ink share |", "|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        f = lambda v: "" if v is None else f"{v:+.3f}"
        L.append(f"| {n} | {f(r['fold_B'][sn])} | {f(r['fold_A'][sn])} | {f(r['rev_B'][sn])} | {r['agree_tequila'][sn]:.3f} | {r['agree_ink9um'][sn]:.3f} | {f(r['agree_baseline argus'].get(sn))} | {r['ink'][sn]:.3f} |")
    L.append("")
open(f"{R}/outputs/scorer_loss/{EO}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
