"""How many letters do the handwriting models identify on real ink maps? (2026-11-19)
Truth: outputs/letters_truth/truth.json (annotator boxes, letters taken from the published edition; letters the editors supplied are left out).
A. Told where each letter is: one 128 px window per truth box (side 1.5 x the box), as in the earlier 60-letter test.
B. Not told: the reader scans the whole region (windows of 500 and 650 map px, stride 75), detections are thinned so that centres are at least
   220 px apart, and the N strongest are kept, N = number of truth letters in the region. A detection counts as a letter found when its centre
   lies in a truth box, and as identified when the class is also right.
Maps: the standard model's map, and the weak model's map (raw and contrast-stretched).
usage: eval_readers.py [extra_map_name=path_template_with_{reg}] ...  -> outputs/letters_truth/readers.md / .json"""
import sys, json, math, numpy as np, torch, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/letters_truth"
sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/greek_htr"); sys.path.insert(0, f"{R}/code/scorer_loss")
import convnextv2 as CN, evaluate as E, dense_lib as DL
LET = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"); dev = "cuda"
import os; TR = os.environ.get("TRUTH", "truth"); T = [t for t in json.load(open(f"{O}/{TR}.json")) if t["ed"] and t["ed_status"] in ("r", "u")]; regs = sorted(set(t["reg"] for t in T))
RUNS = os.environ.get("READERS", "A_plain,B_curriculum,C_realbg,F_curriculum_center").split(","); RT = ("_" + os.environ["READERS_TAG"]) if os.environ.get("READERS_TAG") else ""; M = []   # READERS: comma list of runs under outputs/greek_htr/runs (ensemble); READERS_TAG names the output files
for r in RUNS: ck = E.load(f"{R}/outputs/greek_htr/runs/{r}"); M.append((E.m, E.a, E.variant, E.unet))
def ours(x, which=None):
    ps = []
    for i, (m, a, v, u) in enumerate(M):
        if which is not None and i != which: continue
        E.m, E.a, E.variant, E.unet = m, a, v, u; ps.append(torch.cat([E.predict(x[k:k + 512]) for k in range(0, len(x), 512)]))
    return torch.stack(ps).mean(0)   # [N, 25], last = not a letter
hc = CN.load(); HIDX = [CN.CLASSES.index(l) for l in LET]
@torch.no_grad()
def hell(x):
    k = 86; o = (128 - k) // 2; z = 1 - F.interpolate(x[:, :, o:o + k, o:o + k], size=64, mode="area"); return F.softmax(hc((z - 0.5) / 0.5), 1)[:, HIDX]
def windows(img, cxs, cys, sides):
    out = []
    for cx, cy, s in zip(cxs, cys, sides):
        Mx = np.float32([[128 / s, 0, 64 - cx * 128 / s], [0, 128 / s, 64 - cy * 128 / s]]); out.append(cv2.warpAffine(img, Mx, (128, 128), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    return torch.from_numpy(np.stack(out))[:, None].to(dev)
def stretch(P):
    lo, hi = np.quantile(P[::7, ::7], [0.72, 0.95]); return np.clip((P - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
def maps(reg):
    P0 = np.load(f"{R}/outputs/scorer_loss/wtl/P0_{reg}.npy").astype(np.float32); d = {"standard map": DL.canon(reg), "weak map": P0, "weak map, stretched": stretch(P0)}
    for a in sys.argv[1:]: n, p = a.split("="); X = np.load(p.format(reg=reg)).astype(np.float32); d[n] = X; d[n + ", stretched"] = stretch(X)
    return d
res = {}; rows = []
for reg in regs:
    Tr = [t for t in T if t["reg"] == reg]; y = np.array([LET.index(t["ed"]) for t in Tr]); clear = np.array([t["ed_status"] == "r" for t in Tr])
    cx = [(t["x0"] + t["x1"]) / 2 for t in Tr]; cy = [(t["y0"] + t["y1"]) / 2 for t in Tr]; sd = [1.5 * max(t["x1"] - t["x0"], t["y1"] - t["y0"]) for t in Tr]
    for name, img in maps(reg).items():
        X = windows(img, cx, cy, sd); po = ours(X).cpu().numpy(); ph = hell(X).cpu().numpy(); r = dict(n=len(Tr), n_clear=int(clear.sum()))
        r["told_ours"] = int((po[:, :24].argmax(1) == y).sum()); r["told_ours_clear"] = int((po[:, :24].argmax(1) == y)[clear].sum()); r["told_hell"] = int((ph.argmax(1) == y).sum())
        r["told_ours_notletter"] = int((po.argmax(1) == 24).sum())
        for i, rn in enumerate(RUNS): r[f"told_{rn}"] = int((ours(X, i).cpu().numpy()[:, :24].argmax(1) == y).sum())
        # B: whole-region scan
        det = []
        for s in (500, 650):
            g = np.arange(s // 2, 3072 - s // 2 + 1, 75); gx, gy = np.meshgrid(g, g); gx, gy = gx.ravel(), gy.ravel(); p = ours(windows(img, gx, gy, [s] * len(gx))).cpu().numpy()
            det += [(float(p[i, :24].max()), int(gx[i]), int(gy[i]), int(p[i, :24].argmax())) for i in range(len(gx)) if p[i].argmax() != 24]
        det.sort(reverse=True); keep = []
        for d_ in det:
            if all((d_[1] - k[1]) ** 2 + (d_[2] - k[2]) ** 2 >= 220 ** 2 for k in keep): keep.append(d_)
            if len(keep) == len(Tr): break
        found = set(); ident = set()
        for sc, x, y_, c in keep:
            for j, t in enumerate(Tr):
                if t["x0"] <= x <= t["x1"] and t["y0"] <= y_ <= t["y1"]:
                    found.add(j)
                    if c == y[j]: ident.add(j)
                    break
        r["scan_kept"] = len(keep); r["scan_found"] = len(found); r["scan_identified"] = len(ident); res[f"{reg}|{name}"] = r
        print(reg, name, r, flush=True)
json.dump(res, open(f"{O}/readers_{TR}{RT}.json", "w"), indent=1)
names = list(dict.fromkeys(k.split("|")[1] for k in res)); tot = lambda name, key: sum(res[f"{r}|{name}"][key] for r in regs)
L = [f"Truth letters: {tot(names[0], 'n')} in {len(regs)} regions ({tot(names[0], 'n_clear')} read without doubt in the edition).", "", "| Map | told where: our ensemble | told where: papyrologists' model | not told: letters found | not told: found and identified | 'not a letter' verdicts when told where |", "|---|---|---|---|---|---|"]
for n in names: N = tot(n, "n"); L.append(f"| {n} | {tot(n, 'told_ours')} of {N} | {tot(n, 'told_hell')} of {N} | {tot(n, 'scan_found')} of {N} | {tot(n, 'scan_identified')} of {N} | {tot(n, 'told_ours_notletter')} |")
L += ["", "Single variants of our classifier, told where (standard map): " + ", ".join(f"{rn} {tot(names[0], 'told_' + rn)}" for rn in RUNS), "", "Per region, standard map: " + "; ".join(f"{r} told {res[r + '|' + names[0]]['told_ours']}/{res[r + '|' + names[0]]['n']}, scan {res[r + '|' + names[0]]['scan_identified']}" for r in regs)]
open(f"{O}/readers_{TR}{RT}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
