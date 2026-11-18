"""Score A (thresholded 2um teacher) and B (A after Luna) against Priyank's labels C, plus hallucination stats.
python score_hr.py RUN [RUN ...]"""
import json, sys
import numpy as np
import hrlib, lunalib as L
from luna_run import prepare

CLASS_MIN = 200
REJECT_TO = 0   # Luna 'not_letter' -> unknown (0); set 1 for -> background


def comp_class(C, m):
    c = C[m]; k = c[c > 0]
    if len(k) < CLASS_MIN:
        return 'unlabeled'
    f = (k == 2).mean()
    return 'C_ink' if f >= .8 else 'C_bg' if f <= .2 else 'mixed'


def apply(run_design, P, resp, box_outside):
    A = P['A']; B = A.copy(); lab = P['lab']; per = []
    if run_design == 'a':
        got = {c['number']: c for c in resp.get('candidates', [])}
        for n, c in enumerate(P['comps'], 1):
            m = lab == c['k']; d = got.get(n, {}).get('decision', 'missing')
            if d == 'not_letter':
                B[m & (A == 2)] = REJECT_TO
            elif d == 'unsure':
                B[m & (A == 2)] = 0
            elif d == 'letter' and P.get('comp_t') is not None:
                B[m] = 2   # promote the whole accepted component (p > comp_t) to ink
            per.append(dict(n=n, decision=d, cls=comp_class(P['C'], m), area=int(m.sum()), guess=got.get(n, {}).get('letter_guess', ''),
                            conf=got.get(n, {}).get('confidence')))
    else:
        h, w = A.shape; inbox = np.zeros((h, w), bool); boxes = []
        for b in resp.get('letters', []):
            x0, x1 = sorted((b['x0'], b['x1'])); y0, y1 = sorted((b['y0'], b['y1']))
            X0, X1 = int(x0 * w / 1000), int(np.ceil(x1 * w / 1000)); Y0, Y1 = int(y0 * h / 1000), int(np.ceil(y1 * h / 1000))
            inbox[Y0:Y1, X0:X1] = True
            sub = (slice(Y0, Y1), slice(X0, X1)); Cb = P['C'][sub]; k = Cb[Cb > 0]
            boxes.append(dict(box=[X0, Y0, X1, Y1], guess=b['letter_guess'], conf=b['confidence'],
                              mean_p=float(P['p'][sub].mean()) if Y1 > Y0 and X1 > X0 else 0.0,
                              a_ink_frac=float((A[sub] == 2).mean()) if Y1 > Y0 and X1 > X0 else 0.0,
                              c_known=int(len(k)), c_ink_frac=float((k == 2).mean()) if len(k) else None))
        B[(A == 2) & ~inbox] = box_outside
        for n, c in enumerate(P['comps'], 1):
            m = lab == c['k']
            per.append(dict(n=n, decision='letter' if (inbox[m]).mean() > .5 else 'not_letter', cls=comp_class(P['C'], m), area=int(m.sum())))
        per.append(dict(boxes=boxes))
    return B, per


def score(run, box_outside=1):
    od = hrlib.OUT / 'runs' / run
    recs = [json.loads(l) for l in (od / 'responses.jsonl').read_text().splitlines()]
    th = L.thresholds(); L.REGIONS_FILE = recs[0].get('regions', 'regions.json'); byname = {r['name']: r for r in L.regions()}
    LA, LB, CC = [], [], []; comps = []; boxes = []; flips = dict(C_bg=0, C_ink=0, C_unknown=0); to_unk = dict(C_bg=0, C_ink=0)
    per_region = []
    for rec in recs:
        r = byname[rec['name']]; L.DISPLAY = rec.get('display', L.DISPLAY); P = prepare(r, th, rec['transform'], 0, rec.get('comp_t'), rec.get('deskew', False))
        B, per = apply(rec['design'], P, rec['response'], box_outside)
        A, C = P['A'], P['C']
        if rec['design'] == 'b':
            bx = per.pop()['boxes']; boxes += [dict(b, region=r['name']) for b in bx]
        comps += [dict(c, region=r['name']) for c in per]
        fl = (A == 2) & (B == 1)
        flips['C_bg'] += int((fl & (C == 1)).sum()); flips['C_ink'] += int((fl & (C == 2)).sum()); flips['C_unknown'] += int((fl & (C == 0)).sum())
        fu = (A == 2) & (B == 0); to_unk['C_bg'] += int((fu & (C == 1)).sum()); to_unk['C_ink'] += int((fu & (C == 2)).sum())
        sel = C > 0
        LA.append(A[sel]); LB.append(B[sel]); CC.append(C[sel])
        per_region.append(dict(name=r['name'], A=L.metrics(A[sel], C[sel]), B=L.metrics(B[sel], C[sel])))
    LA, LB, CC = map(np.concatenate, (LA, LB, CC))
    rate = {}
    for cls in ('C_ink', 'C_bg', 'mixed', 'unlabeled', 'all'):
        cc = [c for c in comps if cls == 'all' or c['cls'] == cls]
        rate[cls] = dict(n=len(cc), letter=sum(c['decision'] == 'letter' for c in cc), not_letter=sum(c['decision'] == 'not_letter' for c in cc),
                         unsure=sum(c['decision'] == 'unsure' for c in cc),
                         letter_rate=sum(c['decision'] == 'letter' for c in cc) / max(1, len(cc)))
    res = dict(run=run, regions=len(recs), A=L.metrics(LA, CC), B=L.metrics(LB, CC),
               flips_ink_to_bg=dict(flips, right_fraction=flips['C_bg'] / max(1, flips['C_bg'] + flips['C_ink'])),
               flips_ink_to_unknown=to_unk, component_letter_rates=rate, per_region=per_region)
    if boxes:
        res['boxes'] = dict(n=len(boxes), per_region=len(boxes) / max(1, len(recs)),
                            on_blank=sum(b['a_ink_frac'] < .05 for b in boxes),
                            mostly_C_bg=sum(b['c_known'] >= CLASS_MIN and b['c_ink_frac'] is not None and b['c_ink_frac'] < .2 for b in boxes),
                            mostly_C_ink=sum(b['c_known'] >= CLASS_MIN and b['c_ink_frac'] is not None and b['c_ink_frac'] >= .5 for b in boxes))
    (od / f'score_out{box_outside}.json').write_text(json.dumps(dict(res, comps=comps, box_list=boxes), indent=1))
    return res


if __name__ == '__main__':
    for run in sys.argv[1:]:
        first = json.loads((hrlib.OUT / 'runs' / run / 'responses.jsonl').read_text().splitlines()[0])
        for bo in ((1, 0) if first['design'] == 'b' else (1,)):
            r = score(run, bo)
            print('==', run, 'outside->', bo)
            print(json.dumps({k: v for k, v in r.items() if k != 'per_region'}, indent=1))
