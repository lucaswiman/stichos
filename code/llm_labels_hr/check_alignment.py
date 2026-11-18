"""Overlay regenerated LR teacher on Priyank's labels; teacher-only AP; shift test (is AP maximal at zero offset?)."""
import json, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score, roc_auc_score
import hrlib


def load(r):
    d = hrlib.OUT / 'regions' / r['name']
    t = np.load(d / 'lr-teacher.npy'); v = np.load(d / 'lr-valid.npy')
    c = hrlib.Contract(r['dataset']) if False else None
    return d, t, v


def labels_for(r, _cache={}):
    ds = r['dataset']
    if ds not in _cache:
        _cache[ds] = hrlib.Contract(ds).labels()
    x0, y0, x1, y1 = r['box']
    return np.asarray(_cache[ds][y0:y1, x0:x1])


def overlay(t, v, C, path, scale=0.5):
    g = np.stack([t] * 3, -1).astype(np.float32)
    g[~v] = (30, 30, 50)
    ink_edge = (C == 2) & ~ndi.binary_erosion(C == 2, iterations=2)
    bg_edge = (C == 1) & ~ndi.binary_erosion(C == 1, iterations=2)
    g[ink_edge] = (255, 40, 40); g[bg_edge] = (60, 140, 255)
    im = Image.fromarray(g.astype(np.uint8))
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    im.save(path)


def shift_ap(t, v, C, rng=12, step=3):
    res = {}
    for dy in range(-rng, rng + 1, step):
        for dx in range(-rng, rng + 1, step):
            ts = np.roll(np.roll(t, dy, 0), dx, 1)
            m = (C > 0) & v
            m[:rng] = m[-rng:] = False; m[:, :rng] = m[:, -rng:] = False
            res[(dy, dx)] = average_precision_score(C[m] == 2, ts[m])
    return res


def main():
    regions = json.loads((hrlib.OUT / 'regions.json').read_text())
    only = sys.argv[1:]
    rows = []
    for r in regions:
        if only and not any(s in r['name'] for s in only):
            continue
        d = hrlib.OUT / 'regions' / r['name']
        if not (d / 'lr-teacher.npy').exists():
            continue
        t = np.load(d / 'lr-teacher.npy'); v = np.load(d / 'lr-valid.npy'); C = labels_for(r)
        overlay(t, v, C, d / 'overlay_labels.png')
        m = (C > 0) & v
        ap = average_precision_score(C[m] == 2, t[m]); auc = roc_auc_score(C[m] == 2, t[m])
        sh = shift_ap(t, v, C)
        best = max(sh, key=sh.get)
        row = dict(name=r['name'], split=r['split'], scroll=r['scroll'], ap=ap, auc=auc, ink_frac=float((C[m] == 2).mean()),
                   n=int(m.sum()), cover=float(v[C > 0].mean()), best_shift=best, ap_best_shift=sh[best], ap0=sh[(0, 0)])
        rows.append(row)
        print(json.dumps(row))
    (hrlib.OUT / 'alignment.jsonl').open('a').write(''.join(json.dumps(r) + '\n' for r in rows))


if __name__ == '__main__':
    main()
