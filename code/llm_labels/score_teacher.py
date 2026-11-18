"""AP / ROC-AUC of teacher probabilities against human sparse labels (pixels inside prepared tiles).
Also the holdout protocol of train.py (central 32px of each 128px holdout patch at coordinates.npy).
python score_teacher.py NAME [NAME...] [--holdout]
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, DATA, HOLDOUT, load_dataset, tile_labels, train_subset


def gather(name, i, sub=4):
    p = np.load(OUT / 'teacher' / name / f'{i}.npy')
    tiles, _, labels = load_dataset(i)
    lab = tile_labels(tiles, labels)
    # tiles never overlap (512 grid), so pixels are counted once
    m = lab > 0
    return p[m][::sub].astype(np.float32), (lab[m][::sub] == 2)


def holdout_protocol(name):
    p = np.load(OUT / 'teacher' / name / f'{HOLDOUT}.npy')
    tiles, _, labels = load_dataset(HOLDOUT)
    full = np.zeros(labels.shape, np.float32)
    for k, (y, x) in enumerate(tiles):
        b = full[y:y + 512, x:x + 512]; b[:] = p[k][:b.shape[0], :b.shape[1]]
    c = np.load(DATA / 'prepared' / HOLDOUT / 'coordinates.npy')
    ps, ys = [], []
    for y, x in c:
        s = np.asarray(labels[y + 48:y + 80, x + 48:x + 80]); q = full[y + 48:y + 80, x + 48:x + 80]
        m = s > 0; ps.append(q[m]); ys.append(s[m] == 2)
    p, y = np.concatenate(ps), np.concatenate(ys)
    return dict(ap=average_precision_score(y, p), auc=roc_auc_score(y, p), ink=int(y.sum()), bg=int((~y).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('names', nargs='+'); ap.add_argument('--holdout', action='store_true')
    a = ap.parse_args()
    for name in a.names:
        res = {}
        P, Y = [], []
        for i in train_subset():
            if not (OUT / 'teacher' / name / f'{i}.npy').exists():
                continue
            p, y = gather(name, i)
            P.append(p); Y.append(y)
            res[i[:40]] = round(average_precision_score(y, p), 3) if y.any() and (~y).any() else None
        if P:
            p, y = np.concatenate(P), np.concatenate(Y)
            res['TRAIN_pooled'] = dict(ap=round(average_precision_score(y, p), 4), auc=round(roc_auc_score(y, p), 4), base=round(y.mean(), 3))
        if a.holdout and (OUT / 'teacher' / name / f'{HOLDOUT}.npy').exists():
            p, y = gather(name, HOLDOUT, 1)
            res['HOLDOUT_all_labeled'] = dict(ap=round(average_precision_score(y, p), 4), auc=round(roc_auc_score(y, p), 4), base=round(y.mean(), 3), n=len(y))
            res['HOLDOUT_protocol_core32'] = holdout_protocol(name)
        print(name, json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
