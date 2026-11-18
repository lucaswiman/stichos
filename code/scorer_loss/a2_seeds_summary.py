"""Seed summary for the A2 PL and D3 arms: V-selected step (highest V on ADAPT among 10,25,50,100, else 0) and HOLD AP."""
import json, os, numpy as np
A2 = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss/A2"
arms = ["pl_s0", "pl_s1", "pl_s2", "pl_s3", "d3_s0", "d3_s1", "d3_s2", "d3_s3"]
print("| arm | V-selected step | HOLD AP at selected | change | HOLD AP by step 0/10/25/50/100 | ADAPT V by step | HOLD ink frac at 100 |"); print("|---|---|---|---|---|---|---|")
res = {}
for a in arms:
    f = f"{A2}/{a}/eval.json"
    if not os.path.exists(f): print(f"| {a} | missing |"); continue
    e = json.load(open(f)); st = sorted(int(k) for k in e)
    v0 = e["0"]["ADAPT"]["V"]; best = max((s for s in st if s > 0), key=lambda s: e[str(s)]["ADAPT"]["V"]); sel = best if e[str(best)]["ADAPT"]["V"] > v0 else 0
    ap0 = e["0"]["HOLD"]["AP"]; aps = [e[str(s)]["HOLD"]["AP"] for s in st]
    res[a] = dict(sel=sel, gain=e[str(sel)]["HOLD"]["AP"] - ap0, at25=e["25"]["HOLD"]["AP"] - ap0, at100=e["100"]["HOLD"]["AP"] - ap0, best=max(aps) - ap0)
    print(f"| {a} | {sel} | {e[str(sel)]['HOLD']['AP']:.3f} | {res[a]['gain']:+.3f} | " + " / ".join("%.3f" % x for x in aps) + " | " + " / ".join("%.2f" % e[str(s)]["ADAPT"]["V"] for s in st) + f" | {e['100']['HOLD']['ink']:.2f} |")
for k in ("pl", "d3"):
    r = [v for a, v in res.items() if a.startswith(k)]
    for key, name in (("gain", "V-selected"), ("at25", "fixed step 25"), ("at100", "fixed step 100"), ("best", "best step by labels (reference)")):
        x = np.array([v[key] for v in r]); print(f"{k} {name}: mean {x.mean():+.3f}, range {x.min():+.3f}..{x.max():+.3f}, positive in {(x > 0).sum()}/{len(x)}")
    print(f"{k} selected steps: {[v['sel'] for v in r]}")
