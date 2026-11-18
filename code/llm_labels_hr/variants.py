"""Does Luna's accept signal add value? Compare, on eval regions (whole-letter components, p>0.5):
 A               thresholded teacher
 A+all           promote every component (p>0.5) to ink, no LLM
 A+accepted      promote only components Luna calls 'letter' (no rejections)
 A+random        promote a random subset with the same count as Luna accepted (mean of 20 draws)
 B (as run)      accepted -> promote, not_letter -> unknown, unsure -> unknown"""
import json, sys
import numpy as np
import hrlib, lunalib as L
from luna_run import prepare
run = sys.argv[1]
recs = [json.loads(l) for l in (hrlib.OUT / 'runs' / run / 'responses.jsonl').read_text().splitlines()]
th = L.thresholds(); byname = {r['name']: r for r in L.regions()}
acc = {k: [] for k in ('A', 'A+all', 'A+accepted', 'A+largest(same n)', 'B')}; rnd = [[] for _ in range(20)]; CC = []
rng = np.random.default_rng(0)
for rec in recs:
    P = prepare(byname[rec['name']], th, rec['transform'], 0, rec.get('comp_t'))
    A, C, lab = P['A'], P['C'], P['lab']; sel = C > 0; CC.append(C[sel])
    got = {c['number']: c['decision'] for c in rec['response'].get('candidates', [])}
    dec = [got.get(n, 'missing') for n in range(1, len(P['comps']) + 1)]
    allm = np.isin(lab, [c['k'] for c in P['comps']])
    accm = np.isin(lab, [c['k'] for c, d in zip(P['comps'], dec) if d == 'letter'])
    rejm = np.isin(lab, [c['k'] for c, d in zip(P['comps'], dec) if d != 'letter'])
    X = A.copy(); acc['A'].append(X[sel])
    X = A.copy(); X[allm] = 2; acc['A+all'].append(X[sel])
    X = A.copy(); X[accm] = 2; acc['A+accepted'].append(X[sel])
    X = A.copy(); X[accm] = 2; X[rejm & (A == 2)] = 0; acc['B'].append(X[sel])
    na = sum(d == 'letter' for d in dec)
    big = sorted(range(len(P['comps'])), key=lambda j: -P['comps'][j]['area'])[:na]
    X = A.copy(); X[np.isin(lab, [P['comps'][j]['k'] for j in big])] = 2; acc['A+largest(same n)'].append(X[sel])
    for i in range(20):
        pick = rng.choice(len(P['comps']), na, replace=False) if na else []
        X = A.copy(); X[np.isin(lab, [P['comps'][j]['k'] for j in pick])] = 2; rnd[i].append(X[sel])
C = np.concatenate(CC); out = {}
K = ('coverage', 'ink_precision', 'ink_recall', 'ink_f1', 'kappa_where_both')
for k, v in acc.items():
    m = L.metrics(np.concatenate(v), C); out[k] = {q: round(m[q], 3) for q in K}
ms = [L.metrics(np.concatenate(v), C) for v in rnd]
out['A+random(same n)'] = {q: round(float(np.mean([m[q] for m in ms])), 3) for q in K}
print(json.dumps(out, indent=1)); (hrlib.OUT / 'runs' / run / 'variants.json').write_text(json.dumps(out, indent=1))
