"""Pick A's thresholds on the TRAIN subset only: maximize Cohen's kappa (A vs C on pixels both label)
subject to A labelling >= MIN_COV of the human-labelled pixels."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, train_subset
from score_teacher import gather
from units import TEACHER

MIN_COV = 0.5


def kappa(a, c):
    po = (a == c).mean(); pa = (a == 2).mean(); pc = (c == 2).mean()
    pe = pa * pc + (1 - pa) * (1 - pc)
    return (po - pe) / (1 - pe)


P, Y = [], []
for i in train_subset():
    p, y = gather(TEACHER, i, 2); P.append(p); Y.append(y)
p, y = np.concatenate(P), np.concatenate(Y)
c = np.where(y, 2, 1)
qs = np.quantile(p, np.linspace(0.02, 0.98, 49))
best = None; table = []
for lo in qs:
    for hi in qs:
        if hi <= lo:
            continue
        known = (p < lo) | (p > hi); cov = known.mean()
        if cov < MIN_COV:
            continue
        a = np.where(p > hi, 2, 1)[known]
        k = kappa(a, c[known])
        table.append((float(lo), float(hi), float(cov), float(k)))
        if best is None or k > best[3]:
            best = (float(lo), float(hi), float(cov), float(k))
lo, hi = best[0], best[1]
known = (p < lo) | (p > hi)
a = np.where(p > hi, 2, 1)
res = dict(teacher=TEACHER, t_lo=lo, t_hi=hi, train_coverage=best[2], train_kappa=best[3], min_coverage=MIN_COV,
           train_ink_precision=float((c[p > hi] == 2).mean()), train_bg_npv=float((c[p < lo] == 1).mean()),
           train_ink_recall_of_C=float((p[c == 2] > hi).mean()), train_pixels=int(len(p)))
(OUT / 'thresholds.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
