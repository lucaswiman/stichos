"""Scroll 1 + held-out evaluation of G, Idea 5 (1 cm) and their standardised sum. Writes outputs/scoring_eval/HW/gestalt/eval.json"""
import sys, os, glob, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pages, bench, holdout
from e3_score import load_work, boxes
from gestalt import gestalt_fn, O, R, dev
from scipy.stats import spearmanr
Gs = {t: gestalt_fn(t) for t in ("gestalt_letter", "gestalt_imagenet")}; res = {}
def z(x): x = np.asarray(x, float); return (x - x.mean()) / x.std()
# ---- Scroll 1
nm = bench.names("s1"); src = bench.B("s1")["src"]; AP = bench.B("s1")["AP"]; ok = np.isfinite(AP).all(0); truth = AP[:, ok].mean(1)
paths = {"E4": f"{R}/outputs/scoring_eval/E4/maps/%s.png", "E5": f"{R}/outputs/scoring_eval/E5/maps/%s.png", "E3": f"{R}/outputs/scoring_eval/HW/e3/maps/%s.png"}
cb, nb = boxes()
fine = np.load(f"{O}/../idea5/idea5_linear_scores.npz")["s1"][:, ok].mean(1)
def frames(n, s):
    P = torch.from_numpy(load_work(paths[s] % n)).to(dev)[None, None]; fr = torch.cat([P[..., y:y + sz, x:x + sz] for y, x, sz in cb] if len({c[2] for c in cb}) == 1 else [])
    return F.interpolate(pages.soft_rank(fr), size=192, mode="area")[:, 0].cpu().numpy()
Sf = np.stack([frames(n, s) for n, s in zip(nm, src)])
def s1stats(sc):
    a = bench.conc(sc, truth)[0]; m = src == "E4"; e = bench.conc(sc[m], truth[m])[0]; return dict(all=a, e4=e, spearman=spearmanr(sc, truth).correlation)
S1 = {"fine (Idea 5, 1 cm)": s1stats(fine)}; sc1 = {}
for t, fn in Gs.items(): sc1[t] = fn(Sf.reshape(-1, 192, 192)).reshape(Sf.shape[:2]).mean(1); S1[t] = s1stats(sc1[t]); S1[f"fine + {t}"] = s1stats(z(fine) + z(sc1[t]))
res["s1"] = S1; print(json.dumps(S1, indent=1), flush=True)
# ---- held-out
Sa, ap, key, ref = holdout.a2_data(); P1 = None
fr2 = [(y, x) for y in (0, 1024) for x in (0, 1024)]; fr1 = [(y, x) for y in (0, 1024, 2048) for x in (0, 1024, 2048)]
G2, F1, tr = {t: [] for t in Gs}, [], []; i5 = holdout.idea5_fn("idea5_linear")
for d in sorted(glob.glob(f"{holdout.A2}/*/eval.json")):
    a = os.path.basename(os.path.dirname(d)); e = json.load(open(d))
    for k in sorted((k for k in e if k.isdigit()), key=int):
        f = f"{holdout.A2}/{a}/map{int(k):03d}.npy"
        if not os.path.exists(f) or (k == "0" and a != "none") or a.startswith("i5"): continue
        P = torch.from_numpy(np.load(f).astype(np.float32)).to(dev)
        g = F.interpolate(pages.soft_rank(torch.stack([P[y:y + 2048, x:x + 2048] for y, x in fr2])[:, None]), size=192, mode="area")[:, 0].cpu().numpy()
        for t, fn in Gs.items(): G2[t].append(fn(g).mean())
        h = pages.soft_rank(F.interpolate(torch.stack([P[y:y + 1024, x:x + 1024] for y, x in fr1])[:, None], size=192, mode="area"))[:, 0].cpu().numpy(); F1.append(i5(h).mean())
assert len(F1) == len(key) == 53, (len(F1), len(key))
truth2 = []
for a, k in key: e = json.load(open(f"{holdout.A2}/{a}/eval.json")); truth2.append((e[str(k)]["ADAPT"]["AP"] + e[str(k)]["HOLD"]["AP"]) / 2)
truth2 = np.array(truth2); F1 = np.array(F1)
def h2(sc): rho, sel, orc, bad = holdout.a2_stats(np.asarray(sc), truth2, key); return dict(spearman=spearmanr(sc, truth2).correlation, sel=sel, oracle=orc, bad=bad)
H2 = {"fine (Idea 5, 1 cm, full map)": h2(F1)}
for t in Gs: G2[t] = np.array(G2[t]); H2[t] = h2(G2[t]); H2[f"fine + {t}"] = h2(z(F1) + z(G2[t]))
res["a2"] = H2; print(json.dumps(H2, indent=1))
np.savez(f"{O}/scores.npz", s1_fine=fine, s1_truth=truth, a2_fine=F1, a2_truth=truth2, **{"s1_" + t: v for t, v in sc1.items()}, **{"a2_" + t: v for t, v in G2.items()})
json.dump(res, open(f"{O}/eval.json", "w"), indent=1)
