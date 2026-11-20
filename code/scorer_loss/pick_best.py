"""Label-free pick: of the given candidate names, print the one with the highest mean arrangement contrast over the six cross-fitted
Scroll 1 regions (outputs/scorer_loss/rounds/<region>.json, written by round_eval.py). usage: pick_best.py NAME [NAME ...]"""
import sys, json, numpy as np
S = "/home/lucaswiman/personal/scrollprize/outputs/scorer_loss/rounds"; regs = ["r1", "r2", "r7", "r3", "r4", "r6"]
D = {r: json.load(open(f"{S}/{r}.json")) for r in regs}
sc = {n: float(np.mean([D[r][n]["contrast"] for r in regs])) for n in sys.argv[1:] if all(n in D[r] for r in regs)}
best = max(sc, key=sc.get); print(best); print(" ".join(f"{n}={v:+.4f}" for n, v in sc.items()), file=sys.stderr)
