"""Baseline A (thresholded regenerated 2um teacher), Luna rendering/prompts, scoring."""
import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
import hrlib

OUT = hrlib.OUT
sys.path.insert(0, str(hrlib.ROOT / 'code/llm_labels'))
from score_labels import metrics  # noqa: E402  (identical metric definitions to the previous pilot)

MIN_AREA = 300        # LR px; smaller A-ink components are not sent to Luna (stay as in A)
DISPLAY = 0.7         # display px per LR px
try:
    FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 18)
except OSError:
    FONT = ImageFont.load_default()


REGIONS_FILE = 'regions.json'


def regions(split=None):
    rr = json.loads((OUT / REGIONS_FILE).read_text())
    return [r for r in rr if split is None or r['split'] == split]


def thresholds():
    return json.loads((OUT / 'thresholds.json').read_text())


_LAB = {}


def load_region(r):
    d = OUT / 'regions' / r['name']
    t = np.load(d / 'lr-teacher.npy').astype(np.float32) / 255; v = np.load(d / 'lr-valid.npy')
    if r['dataset'] not in _LAB:
        _LAB[r['dataset']] = hrlib.Contract(r['dataset']).labels()
    x0, y0, x1, y1 = r['box']
    C = np.asarray(_LAB[r['dataset']][y0:y1, x0:x1])
    return t, v, C


def label_A(p, v, lo, hi):
    a = np.zeros(p.shape, np.uint8); a[(p < lo) & v] = 1; a[(p > hi) & v] = 2
    return a


def components(A):
    lab, n = ndi.label(A == 2, structure=np.ones((3, 3)))
    comps = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == k
        if m.sum() < MIN_AREA:
            continue
        comps.append(dict(k=k, sl=sl, area=int(m.sum())))
    return lab, comps


def hr_display(r, size_wh, transform=None):
    """HR probability resized (BOX) to the display size; white = ink."""
    d = OUT / 'regions' / r['name']
    p = np.load(d / 'hr-prob.npy').astype(np.float32)
    im = Image.fromarray((p * 255).clip(0, 255).astype(np.uint8)).resize(size_wh, Image.BOX)
    return np.asarray(im)


def gray_rgb(a, valid):
    g = np.stack([a] * 3, -1).astype(np.uint8)
    g[~valid] = (25, 25, 60)
    return g


TRANSFORMS = {
    None: lambda a: a,
    'mirror': lambda a: a[:, ::-1],
    'rot90': lambda a: np.rot90(a),
}


def block_shuffle(a, valid, block, seed):
    """Texture-shuffle control: permute block x block tiles of the heatmap (destroys letters, keeps blob statistics)."""
    rng = np.random.default_rng(seed)
    h, w = a.shape[:2]; H, W = h // block, w // block
    tiles = [(y, x) for y in range(H) for x in range(W)]
    perm = rng.permutation(len(tiles))
    out = a.copy(); vout = valid.copy()
    for (y, x), j in zip(tiles, perm):
        sy, sx = tiles[j]
        k = rng.integers(4)
        out[y * block:(y + 1) * block, x * block:(x + 1) * block] = np.rot90(a[sy * block:(sy + 1) * block, sx * block:(sx + 1) * block], k)
        vout[y * block:(y + 1) * block, x * block:(x + 1) * block] = np.rot90(valid[sy * block:(sy + 1) * block, sx * block:(sx + 1) * block], k)
    return out, vout


def b64png(im):
    buf = io.BytesIO(); im.save(buf, format='PNG'); return base64.b64encode(buf.getvalue()).decode()


def outline(mask, it=2):
    return mask & ~ndi.binary_erosion(mask, iterations=it)
