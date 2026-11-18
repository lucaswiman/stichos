"""Same-pixel comparison: previous pilot's 9um teacher (teqens_fwd, with its thresholds) vs the regenerated 2um
canonical teacher, on eval regions of the datasets the previous pilot also scored."""
import json, sys
import numpy as np
from sklearn.metrics import average_precision_score
import hrlib, lunalib as L
sys.path.insert(0, str(hrlib.ROOT / 'code/llm_labels'))
import units as U  # noqa: E402

prev_th = json.loads((hrlib.ROOT / 'outputs/llm_labels/thresholds.json').read_text())
th = L.thresholds()
P9, P2, V2, CC, A9, A2 = [], [], [], [], [], []
rows = []
for r in L.regions('eval'):
    f = hrlib.ROOT / 'outputs/llm_labels/teacher/teqens_fwd' / f'{r["dataset"]}.npy'
    if not f.exists() or not (hrlib.OUT / 'regions' / r['name'] / 'lr-teacher.npy').exists():
        continue
    m = U.Mosaic(r['dataset'])
    p9c = U.tiles_to_canvas(m, m.p.astype(np.float32), fill=np.nan)
    cover = U.tiles_to_canvas(m, np.ones((len(m.p), 512, 512), np.uint8)).astype(bool)
    x0, y0, x1, y1 = r['box']
    p9 = p9c[y0:y1, x0:x1]; cv = cover[y0:y1, x0:x1]
    p2, v2, C = L.load_region(r)
    sel = (C > 0) & cv & np.isfinite(p9)
    if sel.sum() == 0 or (C[sel] == 2).sum() == 0:
        continue
    P9.append(p9[sel]); P2.append(p2[sel]); V2.append(v2[sel]); CC.append(C[sel])
    rows.append(dict(name=r['name'], n=int(sel.sum()), ap9=float(average_precision_score(C[sel] == 2, p9[sel])), ap2=float(average_precision_score(C[sel] == 2, p2[sel]))))
p9, p2, v2, C = map(np.concatenate, (P9, P2, V2, CC))
a9 = U.label_A(p9, prev_th['t_lo'], prev_th['t_hi'])
a2 = L.label_A(p2, v2, th['t_lo'], th['t_hi'])
res = dict(regions=rows, n=int(len(C)), ap_9um=float(average_precision_score(C == 2, p9)), ap_2um=float(average_precision_score(C == 2, p2)),
           A_9um=L.metrics(a9, C), A_2um=L.metrics(a2, C))
(hrlib.OUT / 'compare_9um.json').write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != 'regions'}, indent=1))
for r in rows:
    print(r)
