"""Score label sets A (thresholded teacher) and B (A after LLM decisions) against human labels C.
python score_labels.py RUN [--datasets ...]   (datasets default: those in the run's units.pkl)
"""
import sys, json, pickle, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT
import units as U


def metrics(L, C):
    """L, C: label arrays over C-known pixels (C in {1,2}); L in {0,1,2}."""
    known = L > 0
    tp = int(((L == 2) & (C == 2)).sum()); fp = int(((L == 2) & (C == 1)).sum())
    fn_any = int(((L != 2) & (C == 2)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn_any)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    bg_lab = (L == 1) & (C == 1)
    both = known
    a = L[both]; c = C[both]
    po = (a == c).mean() if both.any() else float('nan')
    pa = (a == 2).mean(); pc = (c == 2).mean(); pe = pa * pc + (1 - pa) * (1 - pc)
    kappa = (po - pe) / (1 - pe) if both.any() else float('nan')
    return dict(coverage=float(known.mean()), ink_precision=prec, ink_recall=rec, ink_f1=f1,
                bg_accuracy_where_labeled=float(((L == 1) & (C == 1)).sum() / max(1, ((L > 0) & (C == 1)).sum())),
                bg_recall_of_C=float(bg_lab.sum() / max(1, (C == 1).sum())),
                accuracy_where_both=float(po), kappa_where_both=float(kappa),
                n_C_ink=int((C == 2).sum()), n_C_bg=int((C == 1).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--unsure', default='unknown', choices=['unknown', 'ink'])
    a = ap.parse_args()
    od = OUT / 'runs' / a.run
    allunits = pickle.load(open(od / 'units.pkl', 'rb'))
    dec = {json.loads(l)['uid']: json.loads(l) for l in (od / 'decisions.jsonl').read_text().splitlines()}
    th = U.thresholds()
    ids = sorted({u['id'] for u in allunits})
    LA, LB, CC = [], [], []
    flips = {k: {'C_ink': 0, 'C_bg': 0, 'C_unknown': 0} for k in ('ink->background', 'ink->unknown')}
    n_dec = {}
    for i in ids:
        m = U.Mosaic(i)
        A = np.stack([U.label_A(p.astype(np.float32), th['t_lo'], th['t_hi']) for p in m.p])
        Acan = U.tiles_to_canvas(m, A)
        cover = U.tiles_to_canvas(m, np.ones((len(A), 512, 512), np.uint8)).astype(bool)
        Bcan = Acan.copy()
        for u in allunits:
            if u['id'] != i or u['uid'] not in dec:
                continue
            d = dec[u['uid']]['decision']; n_dec[d] = n_dec.get(d, 0) + 1
            sl = (slice(u['y0'], u['y1']), slice(u['x0'], u['x1']))
            if d == 'background':
                new = 1
            elif d == 'unsure' and a.unsure == 'unknown':
                new = 0
            else:
                continue
            region = Bcan[sl]; c = np.asarray(m.labels[sl])
            key = 'ink->background' if new == 1 else 'ink->unknown'
            mm = u['mask'] & (region == 2)
            flips[key]['C_ink'] += int((c[mm] == 2).sum()); flips[key]['C_bg'] += int((c[mm] == 1).sum()); flips[key]['C_unknown'] += int((c[mm] == 0).sum())
            region[mm] = new
        C = np.asarray(m.labels)
        sel = cover & (C > 0)
        LA.append(Acan[sel]); LB.append(Bcan[sel]); CC.append(C[sel])
    LA, LB, CC = map(np.concatenate, (LA, LB, CC))
    res = dict(run=a.run, datasets=ids, unsure_policy=a.unsure, decisions=n_dec, thresholds=th,
               A=metrics(LA, CC), B=metrics(LB, CC), flips_pixels=flips)
    # flip direction: ink->background is right where C=bg, wrong where C=ink
    fb = flips['ink->background']
    res['flip_summary'] = dict(rejected_px_C_bg_right=fb['C_bg'], rejected_px_C_ink_wrong=fb['C_ink'],
                               rejected_right_fraction=fb['C_bg'] / max(1, fb['C_bg'] + fb['C_ink']),
                               A_ink_precision_baseline=res['A']['ink_precision'])
    (od / f'score_{a.unsure}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'thresholds'}, indent=1))


if __name__ == '__main__':
    main()
