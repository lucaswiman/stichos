"""Label set A (thresholded teacher), candidate units, and contact-sheet rendering."""
import sys, json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, load_dataset, tile_labels

TEACHER = 'teqens_fwd'
GRID = 256      # split large components on this (global, tile-aligned) grid
MIN_AREA = 150  # smaller A-ink pieces are not sent to the LLM (stay as in A)
CROP = 576      # context crop in native pixels (~5.4 mm)
PANEL = 320     # rendered panel size


def thresholds():
    return json.loads((OUT / 'thresholds.json').read_text())


def label_A(p, t_lo, t_hi):
    a = np.zeros(p.shape, np.uint8)
    a[p < t_lo] = 1; a[p > t_hi] = 2
    return a


class Mosaic:
    """Random access crops across a dataset's prepared 512 tiles (zeros where not prepared)."""

    def __init__(self, i, teacher=TEACHER):
        self.id = i
        self.tiles, self.ct, self.labels = load_dataset(i)
        self.lookup = {(int(y), int(x)): k for k, (y, x) in enumerate(self.tiles)}
        self.p = np.load(OUT / 'teacher' / teacher / f'{i}.npy')
        self.lab = tile_labels(self.tiles, self.labels)
        # CT projection: mean of planes 4..11 (offsets -4..+3 around the surface)
        self.proj = np.stack([np.asarray(self.ct[k][:, :, 4:12], np.float32).mean(-1) for k in range(len(self.tiles))])
        self.valid = np.stack([np.asarray(self.ct[k][:, :, 8]) > 0 for k in range(len(self.tiles))])

    def crop(self, arr, y0, x0, size, fill=0):
        out = np.full((size, size) + arr.shape[3:], fill, arr.dtype)
        for ty in range((y0 // 512) * 512, y0 + size, 512):
            for tx in range((x0 // 512) * 512, x0 + size, 512):
                k = self.lookup.get((ty, tx))
                if k is None:
                    continue
                ys, ye = max(y0, ty), min(y0 + size, ty + 512); xs, xe = max(x0, tx), min(x0 + size, tx + 512)
                out[ys - y0:ye - y0, xs - x0:xe - x0] = arr[k][ys - ty:ye - ty, xs - tx:xe - tx]
        return out


def tiles_to_canvas(mos, arr, fill=0):
    """[N,512,512] per-tile array -> global canvas of the label shape (fill outside prepared tiles)."""
    h, w = mos.labels.shape
    out = np.full((h, w), fill, arr.dtype)
    for k, (y, x) in enumerate(mos.tiles):
        b = out[y:y + 512, x:x + 512]; b[:] = arr[k][:b.shape[0], :b.shape[1]]
    return out


def make_units(mos, A):
    """Connected components of A-ink on the global canvas (8-connected), split on a global GRID.
    Unit = dict(y0,x0,y1,x1 global bbox, mask bool of bbox, area, mean_p)."""
    units = []
    ink = tiles_to_canvas(mos, (A == 2)).astype(bool)
    P = None
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    for ci, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == ci
        Y0, X0 = sl[0].start, sl[1].start
        gy = (np.arange(sl[0].start, sl[0].stop) // GRID)[:, None]; gx = (np.arange(sl[1].start, sl[1].stop) // GRID)[None, :]
        cell = gy * 100000 + gx
        for c in np.unique(cell[comp]):
            m = comp & (cell == c)
            area = int(m.sum())
            if area < MIN_AREA:
                continue
            yy, xx = np.nonzero(m)
            y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
            units.append(dict(y0=int(Y0 + y0), x0=int(X0 + x0), y1=int(Y0 + y1), x1=int(X0 + x1), area=area,
                              mask=m[y0:y1, x0:x1].copy()))
    return units


def unit_canvas_mask(u, y0, x0, size):
    """Unit mask placed into a size x size window whose top-left is (y0, x0) in global coords."""
    m = np.zeros((size, size), bool)
    ys, ye = max(u['y0'], y0), min(u['y1'], y0 + size); xs, xe = max(u['x0'], x0), min(u['x1'], x0 + size)
    if ye > ys and xe > xs:
        m[ys - y0:ye - y0, xs - x0:xe - x0] = u['mask'][ys - u['y0']:ye - u['y0'], xs - u['x0']:xe - u['x0']]
    return m


def stretch(a, valid):
    v = a[valid]
    if v.size < 100:
        return np.zeros(a.shape, np.uint8)
    lo, hi = np.percentile(v, [1, 99.5])
    out = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    out[~valid] = 0
    return (out * 255).astype(np.uint8)


def heat_rgb(p, valid, lo=0.25, hi=0.75):
    """Teacher heatmap: dark blue (no ink) -> yellow/white (ink)."""
    t = np.clip((p - lo) / (hi - lo), 0, 1)
    r = np.clip(t * 2, 0, 1); g = np.clip(t * 2 - 0.6, 0, 1); b = np.clip(0.35 - t * 0.35 + np.clip(t * 3 - 2, 0, 1), 0, 1)
    rgb = (np.stack([r, g, b], -1) * 255).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def outline(mask):
    return mask & ~ndi.binary_erosion(mask, iterations=2)


def render_unit(mos, A, u, num):
    y0 = (u['y0'] + u['y1']) // 2 - CROP // 2; x0 = (u['x0'] + u['x1']) // 2 - CROP // 2
    proj = mos.crop(mos.proj, y0, x0, CROP); valid = mos.crop(mos.valid, y0, x0, CROP, False)
    p = mos.crop(mos.p.astype(np.float32), y0, x0, CROP)
    m = unit_canvas_mask(u, y0, x0, CROP)
    ol = ndi.binary_dilation(outline(m), iterations=1)
    ct = np.repeat(stretch(proj, valid)[..., None], 3, -1)
    hm = heat_rgb(p, valid)
    ct_o = ct.copy(); ct_o[ol] = (255, 40, 40)
    hm_o = hm.copy(); hm_o[ol] = (255, 40, 40)
    # a light crosshair margin marker on the clean CT panel so the unit can be located without covering strokes
    row = np.concatenate([ct, np.full((CROP, 6, 3), 255, np.uint8), ct_o, np.full((CROP, 6, 3), 255, np.uint8), hm_o], 1)
    img = Image.fromarray(row).resize((int(row.shape[1] * PANEL / CROP), PANEL), Image.BILINEAR)
    canvas = Image.new('RGB', (img.width, img.height + 30), 'white')
    canvas.paste(img, (0, 30))
    d = ImageDraw.Draw(canvas)
    try:
        f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
    except OSError:
        f = ImageFont.load_default()
    d.text((6, 3), f'#{num}', fill='black', font=f)
    return canvas


def contact_sheet(mos_by_id, A_by_id, items, path):
    """items: list of (dataset_id, unit, num)."""
    rows = [render_unit(mos_by_id[i], A_by_id[i], u, n) for i, u, n in items]
    W = max(r.width for r in rows); H = sum(r.height + 8 for r in rows)
    sheet = Image.new('RGB', (W, H), 'white'); y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 8
    sheet.save(path)
    return sheet


def label_overlay(ct_rgb, lab):
    out = ct_rgb.astype(np.float32).copy()
    g = lab == 2; b = lab == 1
    out[g] = out[g] * .45 + np.array([40, 220, 40]) * .55
    out[b] = out[b] * .55 + np.array([40, 90, 255]) * .45
    return out.astype(np.uint8)


def render_reference(mos, A, u, num):
    y0 = (u['y0'] + u['y1']) // 2 - CROP // 2; x0 = (u['x0'] + u['x1']) // 2 - CROP // 2
    proj = mos.crop(mos.proj, y0, x0, CROP); valid = mos.crop(mos.valid, y0, x0, CROP, False)
    p = mos.crop(mos.p.astype(np.float32), y0, x0, CROP)
    lab = np.zeros((CROP, CROP), np.uint8)
    ys, ye = max(0, y0), min(mos.labels.shape[0], y0 + CROP); xs, xe = max(0, x0), min(mos.labels.shape[1], x0 + CROP)
    if ye > ys and xe > xs:
        lab[ys - y0:ye - y0, xs - x0:xe - x0] = mos.labels[ys:ye, xs:xe]
    m = unit_canvas_mask(u, y0, x0, CROP)
    ol = ndi.binary_dilation(outline(m), iterations=1)
    ct = np.repeat(stretch(proj, valid)[..., None], 3, -1)
    hm = heat_rgb(p, valid); hm[ol] = (255, 40, 40)
    lo = label_overlay(ct, lab); lo[ol] = (255, 40, 40)
    sep = np.full((CROP, 6, 3), 255, np.uint8)
    row = np.concatenate([ct, sep, hm, sep, lo], 1)
    img = Image.fromarray(row).resize((int(row.shape[1] * PANEL / CROP), PANEL), Image.BILINEAR)
    canvas = Image.new('RGB', (img.width, img.height + 30), 'white'); canvas.paste(img, (0, 30))
    d = ImageDraw.Draw(canvas)
    try:
        f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 20)
    except OSError:
        f = ImageFont.load_default()
    frac = u['c_ink'] / max(1, u['c_ink'] + u['c_bg'])
    verdict = 'expert: INK' if frac >= .5 else 'expert: BACKGROUND'
    d.text((6, 3), f'Reference R{num}: {verdict} ({100 * frac:.0f}% of labelled outline pixels are ink)', fill='black', font=f)
    return canvas


def reference_sheet(mos, A, units, path):
    rows = [render_reference(mos, A, u, n + 1) for n, u in enumerate(units)]
    W = max(r.width for r in rows); H = sum(r.height + 8 for r in rows)
    sheet = Image.new('RGB', (W, H), 'white'); y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 8
    sheet.save(path)
    return sheet
