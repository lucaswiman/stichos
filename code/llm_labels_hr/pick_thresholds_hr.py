"""Baseline A thresholds on TRAIN regions only (same criterion as the previous pilot's pick_thresholds.py:
maximise kappa of A vs C on pixels both label, subject to A labelling >= 50% of C-known pixels).
Also reports teacher-only AP per split."""
import json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import lunalib as L

MIN_COV = 0.5


def kappa(a, c):
    po = (a == c).mean(); pa = (a == 2).mean(); pc = (c == 2).mean(); pe = pa * pc + (1 - pa) * (1 - pc)
    return (po - pe) / (1 - pe)


def gather(split):
    P, Y, V = [], [], []
    for r in L.regions(split):
        p, v, C = L.load_region(r); m = C > 0
        P.append(p[m]); Y.append(C[m] == 2); V.append(v[m])
    return np.concatenate(P), np.concatenate(Y), np.concatenate(V)


def main():
    p, y, v = gather('train'); c = np.where(y, 2, 1)
    qs = np.unique(np.quantile(p[v], np.linspace(0.02, 0.98, 49)))
    best = None
    for lo in qs:
        for hi in qs:
            if hi <= lo:
                continue
            known = v & ((p < lo) | (p > hi)); cov = known.mean()
            if cov < MIN_COV:
                continue
            k = kappa(np.where(p > hi, 2, 1)[known], c[known])
            if best is None or k > best[3]:
                best = (float(lo), float(hi), float(cov), float(k))
    lo, hi = best[:2]
    res = dict(teacher='canonical_2um_regenerated', t_lo=lo, t_hi=hi, train_coverage=best[2], train_kappa=best[3], min_coverage=MIN_COV,
               train_ink_precision=float((c[v & (p > hi)] == 2).mean()), train_bg_npv=float((c[v & (p < lo)] == 1).mean()),
               train_pixels=int(len(p)))
    for split in ('train', 'eval'):
        pp, yy, vv = gather(split)
        res[f'{split}_teacher_AP'] = float(average_precision_score(yy, pp)); res[f'{split}_teacher_AUC'] = float(roc_auc_score(yy, pp))
        res[f'{split}_ink_base_rate'] = float(yy.mean()); res[f'{split}_n'] = int(len(yy)); res[f'{split}_ink'] = int(yy.sum())
    (L.OUT / 'thresholds.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
