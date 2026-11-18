"""L3 data split + cache. Held-out: whole segments (never trained). Train: random tiles from all other segments.
python l3_data.py  -> outputs/scoring_eval/L3/split.json, cache/{ct,lab,meta}.npy for training tiles
"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/llm_labels')
from common import DATA, load_dataset, tile_labels, rows
R = Path('/home/lucaswiman/personal/scrollprize'); O = R / 'outputs/scoring_eval/L3'; C = O / 'cache'

HELD = {  # id prefixes of held-out whole segments (2 per scroll, chosen for many contiguous labelled 2x2 tile blocks)
    'PHerc0814': ['full-814-native-acw-20260921-w058', 'full-814-native-acw-20260921-w031'],
    'PHerc0841': ['full-841-native-acw-20260921-w045', 'full-841-native-acw-20260921-w040'],
    'PHerc0009B': ['9b-expanded-20250919131352-approved-r000002', 'full-9b-published-20250919130642-legacyuv20-v1'],
}

def held_ids():
    rs = rows(); out = []
    for s, pre in HELD.items():
        for p in pre:
            m = sorted(i for i in rs if i.startswith(p) and rs[i]['scroll'] == s)
            assert m, p
            out.append(m[0])
    return out

def pitch(i): return 8.640 if '9b' in i.lower() or 'PHerc0009B' in i else 9.36

def make():
    rs = rows(); H = held_ids(); rng = np.random.default_rng(0)
    pool = []
    for i, r in rs.items():
        if i in H or r['role'] != 'train': continue
        pool += [(i, k) for k in range(r['tiles'])]
    per = {}
    for i, k in pool: per.setdefault(rs[i]['scroll'], []).append((i, k))
    pick = []
    for s, l in per.items():
        idx = rng.permutation(len(l))[:600]; pick += [l[j] for j in sorted(idx)]
    pick.sort()
    C.mkdir(parents=True, exist_ok=True)
    ct = np.lib.format.open_memmap(C / 'ct.npy', 'w+', np.uint8, (len(pick), 512, 512, 16))
    lab = np.zeros((len(pick), 512, 512), np.uint8); meta = []
    cur = None
    for n, (i, k) in enumerate(pick):
        if cur != i:
            tiles, ctm, labels = load_dataset(i); L = tile_labels(tiles, labels); cur = i
        ct[n] = ctm[k]; lab[n] = L[k]; meta.append((i, int(k)))
    ct.flush(); np.save(C / 'lab.npy', lab); json.dump(meta, open(C / 'meta.json', 'w'))
    json.dump(dict(held=H, n_train_tiles=len(pick), train_segments=sorted({m[0] for m in meta})), open(O / 'split.json', 'w'), indent=1)
    print('train tiles', len(pick), 'ink px', int((lab == 2).sum()), 'bg px', int((lab == 1).sum()))

if __name__ == '__main__':
    print(held_ids()); make()
