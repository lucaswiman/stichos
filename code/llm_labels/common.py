import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/lucaswiman/personal/scrollprize')
DATA = ROOT / 'data/studio-training-data/donor-studio-resunet-scratch-20260926'
OUT = ROOT / 'outputs/llm_labels'
HOLDOUT = '841-expanded-layer-03-approved-r000001'


def rows():
    d = json.loads((DATA / 'data.json').read_text())
    return {r['id']: r for r in d['segments'] if r['samples']}


def train_subset(n_per_scroll=4, seed=0, lo=8, hi=35):
    rs = rows(); rng = np.random.default_rng(seed); out = []
    for scroll in ('PHerc0814', 'PHerc0841', 'PHerc0009B'):
        cands = sorted(i for i, r in rs.items() if r['role'] == 'train' and r['scroll'] == scroll and lo <= r['tiles'] <= hi)
        cats = {}
        for i in cands:
            cats.setdefault(rs[i]['category'], []).append(i)
        pick = []
        # round-robin over categories for diversity
        keys = sorted(cats)
        for k in keys:
            rng.shuffle(cats[k])
        while len(pick) < n_per_scroll and any(cats.values()):
            for k in keys:
                if cats[k] and len(pick) < n_per_scroll:
                    pick.append(cats[k].pop())
        out += pick
    return out


def load_dataset(i):
    p = DATA / 'prepared' / i
    tiles = np.load(p / 'tiles.npy')
    ct = np.load(p / 'ct-tiles.npy', mmap_mode='r')
    labels = np.load(p / 'labels.npy', mmap_mode='r')
    return tiles, ct, labels


def tile_labels(tiles, labels):
    """[N,512,512] uint8 label crops (0 outside canvas)."""
    h, w = labels.shape; out = np.zeros((len(tiles), 512, 512), np.uint8)
    for k, (y, x) in enumerate(tiles):
        b = labels[y:y + 512, x:x + 512]; out[k, :b.shape[0], :b.shape[1]] = b
    return out
