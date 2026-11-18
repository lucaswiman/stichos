"""Idea 6 summary: HOLD label AP by step for plain pseudo-labels (pl) vs pseudo-labels passed through the handwriting cleaner (pplf, pplp)."""
import json, os, glob, numpy as np
A2 = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss/A2"; out = []; P = lambda s: (out.append(s), print(s))
arms = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{A2}/*/eval.json")); arms = [a for a in arms if a.split("_s")[0] in ("pl", "pplf", "pplp", "oracle")]
P("| arm | HOLD AP by step 0 / 10 / 25 / 50 / 100 | best step by labels | change at step 25 | at 50 | at 100 | scorer-selected step (V) | change at selected |"); P("|---|---|---|---|---|---|---|---|"); res = {}
for a in arms:
    e = json.load(open(f"{A2}/{a}/eval.json")); st = sorted(int(k) for k in e); ap = {s: e[str(s)]["HOLD"]["AP"] for s in st}; v = {s: e[str(s)]["ADAPT"]["V"] for s in st}
    best = max((s for s in st if s > 0), key=lambda s: v[s]); sel = best if v[best] > v[0] else 0
    res[a] = dict(d25=ap[25] - ap[0], d50=ap[50] - ap[0], d100=ap[100] - ap[0], sel=ap[sel] - ap[0], best=max(ap.values()) - ap[0])
    P(f"| {a} | " + " / ".join(f"{ap[s]:.3f}" for s in st) + f" | {max(ap, key=ap.get)} | {res[a]['d25']:+.3f} | {res[a]['d50']:+.3f} | {res[a]['d100']:+.3f} | {sel} | {res[a]['sel']:+.3f} |")
P("")
for k in ("pl", "pplf", "pplp"):
    r = [v for a, v in res.items() if a.split("_s")[0] == k]
    if r: P(f"{k} (n={len(r)}): mean change at step 25 {np.mean([x['d25'] for x in r]):+.3f}, 50 {np.mean([x['d50'] for x in r]):+.3f}, 100 {np.mean([x['d100'] for x in r]):+.3f}, scorer-selected {np.mean([x['sel'] for x in r]):+.3f}, best-by-labels {np.mean([x['best'] for x in r]):+.3f}")
open(f"{A2}/ppl_summary.md", "w").write("\n".join(out) + "\n")
