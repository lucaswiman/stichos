"""Regenerate Priyank's canonical-2um HR teacher on small regions of his labelled 9um canvases.

Reimplements (does not import/execute) the pieces of his backed-up recipe:
  - donor-labels-20260906/expansion/volume_sampling.py  Surface.points / Volume.sample
  - donor-spirals-20260921/scripts/infer_hr_rois.py     load_contract / render / infer / remap
  - donor-labels-20260906/expansion/expanded_inference.py  (original-label 'expanded' canvases)
Coordinate rule for every family: an HR pixel j has physical UV centre origin_um + (j+.5)*hr_pitch,
an LR label pixel i has centre origin_um + (i+.5)*lr_pitch (so j = (i+.5)*ratio-.5).
"""
from __future__ import annotations
import json, math, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter

Image.MAX_IMAGE_PIXELS = None
ROOT = Path('/home/lucaswiman/personal/scrollprize')
EXT = ROOT / 'data/studio-training-data/backup_extracted/remote/home/ubuntu'
SP = EXT / 'donor-spirals-20260921'
EXP = EXT / 'donor-labels-20260906/expansion'
STUDIO = ROOT / 'data/studio-training-data/donor-studio-resunet-scratch-20260926'
CHUNKS = ROOT / 'data/hr_chunks'
OUT = ROOT / 'outputs/llm_labels_hr'
CKPT = ROOT / 'data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt'
SCROLL_DIR = {'PHerc0814': '814', 'PHerc0841': '841', 'PHerc0009B': '9B'}
OFFS = np.arange(-31, 31, dtype=np.float32)


def rj(p):
    return json.loads(Path(p).read_text())


def resolve(p):
    p = str(p)
    if p.startswith('/home/ubuntu/'):
        return EXT / p[len('/home/ubuntu/'):]
    raise ValueError(p)


def segments():
    return {s['id']: s for s in rj(STUDIO / 'data.json')['segments']}


# ---------------------------------------------------------------- surface (port of volume_sampling.Surface)
class Surface:
    def __init__(self, path, geometry_um, ct_um, matrix=None, geometry_shape=None):
        p = Path(path)
        self.meta = rj(p / 'meta.json')
        self.a = np.stack([np.asarray(Image.open(p / (k + '.tif')), np.float32) for k in 'xyz'], -1)
        self.valid = np.isfinite(self.a).all(-1) & (self.a >= 0).all(-1)
        if geometry_shape is not None:
            self.valid &= (self.a < np.asarray(geometry_shape)[::-1]).all(-1)
        if matrix is not None:
            m = np.asarray(matrix, np.float32)
            self.a = self.a @ m[:, :3].T + m[:, 3]
        self.scale = np.asarray(self.meta['scale'])
        self.pitch = np.array([geometry_um / self.scale[0], geometry_um / self.scale[1]])
        self.ct_um = ct_um

    def points(self, ys, xs, pitch_um):
        gy, gx = np.meshgrid((np.asarray(ys, dtype=np.float32) + .5) * np.float32(pitch_um / self.pitch[1]),
                             (np.asarray(xs, dtype=np.float32) + .5) * np.float32(pitch_um / self.pitch[0]), indexing='ij')
        iy = np.floor(gy).astype(int); ix = np.floor(gx).astype(int)
        valid = (iy >= 0) & (ix >= 0) & (iy < self.a.shape[0] - 1) & (ix < self.a.shape[1] - 1)
        iy = np.clip(iy, 0, self.a.shape[0] - 2); ix = np.clip(ix, 0, self.a.shape[1] - 2)
        v = gy - iy.astype(np.float32); u = gx - ix.astype(np.float32)
        a, b, c, d = self.a[iy, ix], self.a[iy, ix + 1], self.a[iy + 1, ix], self.a[iy + 1, ix + 1]
        valid &= self.valid[iy, ix] & self.valid[iy, ix + 1] & self.valid[iy + 1, ix] & self.valid[iy + 1, ix + 1]
        xyz = (1 - u)[..., None] * (1 - v)[..., None] * a + u[..., None] * (1 - v)[..., None] * b + (1 - u)[..., None] * v[..., None] * c + u[..., None] * v[..., None] * d
        dx = (1 - v)[..., None] * (b - a) + v[..., None] * (d - c); dy = (1 - u)[..., None] * (c - a) + u[..., None] * (d - b)
        n = np.cross(dy, dx); length = np.linalg.norm(n, axis=-1); valid &= length > 1e-6
        n *= 1 / np.maximum(length, 1e-6)[..., None]
        max_edge = np.maximum.reduce([np.linalg.norm(b - a, axis=-1), np.linalg.norm(c - a, axis=-1),
                                      np.linalg.norm(d - b, axis=-1), np.linalg.norm(d - c, axis=-1)])
        valid &= max_edge < 5 * max(self.pitch) / self.ct_um
        xyz[~valid] = -1; n[~valid] = 0
        return xyz, n, valid


# ---------------------------------------------------------------- dataset contracts
class Contract:
    """Everything needed to render HR for an arbitrary LR box of one labelled canvas."""

    def __init__(self, ds_id):
        self.id = ds_id
        seg = segments()[ds_id]
        self.seg = seg; self.category = seg['category']; self.scroll = seg['scroll']
        sd = SP / SCROLL_DIR[self.scroll]
        if self.category == 'hr-rois':
            folder = sd / 'hr-rois' / ds_id
            roi = rj(folder / 'roi.json'); b = rj(folder / 'hr-prediction.json')['binding']
            src = rj(sd / 'config/hr-source.json'); scan = rj(sd / 'config/scan.json')
            assert b['direction_transport']['matrix_native_to_hr'] == src['matrix_native_to_hr']
            self.mesh = resolve(roi['parent_mesh'])
            self.lr = float(b['lr_pitch_um']); self.hp = float(b['hr_pitch_um'])
            self.surface = Surface(self.mesh, self.lr, self.hp, src['matrix_native_to_hr'], scan['shape_zyx'])
            self.origin_um = np.asarray(b['hr_uv_origin_um'], np.float64)
            self.canonical_sign = int(b['canonical_normal_sign'])
            self.url = src['source_url']; self.scan = src['scan_id']
            self._check_beta(roi['lr_crop_xyxy'], roi['parent_canvas_yx'])
            self.reference = dict(binding=b)
            self.labels_path = STUDIO / 'labels_x/labels/hr-rois' / ds_id / 'labels.png'
        elif self.category == 'full-canvases':
            sid = ds_id.split('-', 2)[2]
            surf = rj(sd / 'results' / sid / 'surface.json'); prep = rj(sd / 'prepared' / sid / 'prepared.json')
            src = rj(sd / 'config/hr-source.json'); scan = rj(sd / 'config/scan.json')
            m = prep.get('source') or prep['mesh']
            self.mesh = resolve(m) if m.startswith('/') else SP / m
            self.lr = float(surf['pixelSizeUm']); self.hp = float(src['pitch_um'])
            self.surface = Surface(self.mesh, self.lr, self.hp, src['matrix_native_to_hr'], scan['shape_zyx'])
            beta = self._check_beta([0, 0, surf['width'], surf['height']], [surf['height'], surf['width']])
            self.origin_um = (beta - .5) * self.lr
            order = surf['productionDepthOrder']
            native_sign = 1 if order['direction'] == 'forward' else -1
            self.canonical_sign = -native_sign * (1 if np.linalg.det(np.asarray(src['matrix_native_to_hr'])[:, :3]) > 0 else -1)
            self.url = src['source_url']; self.scan = src['scan_id']
            # cross-check against his retained band binding, if any
            self.reference = {}
            for p in sorted((sd / 'hr-rois').glob(f'work-{ds_id}-band*/band-remap.json'))[:1]:
                rb = rj(p)['binding']; self.reference = dict(binding=rb)
                assert np.allclose(rb['hr_uv_origin_um'], self.origin_um), (rb['hr_uv_origin_um'], self.origin_um)
                assert rb['canonical_normal_sign'] == self.canonical_sign
            self.labels_path = None
        elif self.category == 'original-labels':
            folder = sd / 'original-labels' / ds_id
            case = rj(folder / 'source-dataset.json'); ds = rj(folder / 'dataset.json')
            self.mesh = EXP / case['mesh']
            self.lr = float(case['target_um']); self.hp = float(case['hr_um'])
            self.surface = Surface(self.mesh, case['geometry_um'], self.hp, case['matrix_to_hr'], case.get('geometry_shape'))
            self.origin_um = np.zeros(2)
            tid = ds['labelingOrientation']['teacher_id']
            self.canonical_sign = {'canonical-forward': 1, 'canonical-reverse': -1}[tid]
            self.url = case['volume_url']; self.scan = case['source_volume']
            self.reference = dict(case={k: case[k] for k in ('geometry_um', 'hr_um', 'target_um', 'shape')})
            self.labels_path = None
        else:
            raise ValueError(self.category)
        self.ratio = self.lr / self.hp
        meta = json.loads(http_get(self.url.rstrip('/') + '/0/.zarray'))
        self.vshape = np.array(meta['shape']); self.vchunks = np.array(meta['chunks'])
        assert meta['compressor'] is None and meta['dtype'] == '|u1' and meta.get('dimension_separator') == '/'

    def _check_beta(self, crop, canvas_yx):
        rows, cols = self.surface.a.shape[:2]; scale = np.asarray(self.surface.meta['scale'], np.float32)
        assert [math.floor(rows / float(scale[1]) + .5), math.floor(cols / float(scale[0]) + .5)] == list(canvas_yx)
        lh, lw = canvas_yx
        beta = np.asarray([np.float32(cols / (2 * scale[0])) + np.float32(-.5 * (lw - 1)),
                           np.float32(rows / (2 * scale[1])) + np.float32(-.5 * (lh - 1))], np.float64)
        if self.category == 'hr-rois':
            origin = (np.array(crop[:2], np.float64) + beta - .5) * self.lr
            ref = np.asarray(rj(SP / SCROLL_DIR[self.scroll] / 'hr-rois' / self.id / 'hr-prediction.json')['binding']['hr_uv_origin_um'])
            assert np.allclose(origin, ref), (origin, ref)
        return beta

    def labels(self):
        if self.labels_path is not None:
            return np.asarray(Image.open(self.labels_path))
        return np.load(STUDIO / 'prepared' / self.id / 'labels.npy', mmap_mode='r')

    def region_grid(self, box):
        """box=(x0,y0,x1,y1) in LR label coords -> (shift_xy for Surface.points, hr shape)."""
        x0, y0, x1, y1 = box
        origin = self.origin_um + np.array([x0, y0], np.float64) * self.lr
        return origin / self.hp, (math.ceil((y1 - y0) * self.ratio), math.ceil((x1 - x0) * self.ratio))

    def tile_points(self, shift, y, x, h, w):
        return self.surface.points(np.arange(y, y + h) + shift[1], np.arange(x, x + w) + shift[0], self.hp)


# ---------------------------------------------------------------- chunk store
_local = threading.local()


def http_get(url, ok404=False):
    import requests
    if not hasattr(_local, 's'):
        _local.s = requests.Session()
    for attempt in range(8):
        try:
            r = _local.s.get(url, timeout=(20, 120))
            if r.status_code == 404 and ok404:
                return None
            r.raise_for_status(); return r.content
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(30, 2 ** attempt))


def chunk_path(scan, key):
    return CHUNKS / scan / '0' / '/'.join(map(str, key))


def tile_keys(c, shift, y, x, h, w):
    """Chunks touched by all 62 samples (+1 voxel trilinear halo) of one HR tile, per 16x16 cell."""
    xyz, n, good = c.tile_points(shift, y, x, h, w)
    keys = set()
    for yy in range(0, h, 16):
        for xx in range(0, w, 16):
            g = good[yy:yy + 16, xx:xx + 16]
            if not g.any():
                continue
            p = xyz[yy:yy + 16, xx:xx + 16][g]; nn = n[yy:yy + 16, xx:xx + 16][g]
            ends = np.concatenate((p - 31 * nn, p + 30 * nn))[:, ::-1]
            lo = np.maximum(0, np.floor(ends.min(0)).astype(np.int64))
            hi = np.minimum(c.vshape, np.ceil(ends.max(0)).astype(np.int64) + 1)
            if (lo >= hi).any():
                continue
            ch = c.vchunks
            for z in range(lo[0] // ch[0], (hi[0] - 1) // ch[0] + 1):
                for yk in range(lo[1] // ch[1], (hi[1] - 1) // ch[1] + 1):
                    for xk in range(lo[2] // ch[2], (hi[2] - 1) // ch[2] + 1):
                        keys.add((int(z), int(yk), int(xk)))
    return keys


def download(scan, url, keys, workers=48, log=print):
    """Fetch missing chunks to CHUNKS/scan; absent public chunks get a .404 marker. Returns bytes fetched."""
    todo = [k for k in keys if not chunk_path(scan, k).exists() and not chunk_path(scan, k).with_suffix('.404').exists()]
    got = [0, 0, 0]; lock = threading.Lock(); t0 = time.time()

    def one(k):
        b = http_get(url.rstrip('/') + '/0/' + '/'.join(map(str, k)), ok404=True)
        p = chunk_path(scan, k); p.parent.mkdir(parents=True, exist_ok=True)
        if b is None:
            p.with_suffix('.404').touch()
        else:
            assert len(b) == 128 ** 3, len(b)
            tmp = p.with_name(p.name + '.part'); tmp.write_bytes(b); tmp.replace(p)
        with lock:
            got[0] += 1; got[1] += 0 if b is None else len(b); got[2] += b is None
            if got[0] % 500 == 0:
                log(f'  dl {got[0]}/{len(todo)} {got[1] / 1e9:.1f}GB 404={got[2]} {got[1] / 1e6 / max(1, time.time() - t0):.0f}MB/s')
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    return got[1], len(todo), got[2]


class LocalVolume:
    def __init__(self, scan, shape, chunks):
        self.scan = scan; self.shape = np.asarray(shape); self.chunks = np.asarray(chunks)

    def get_chunk(self, key):
        p = chunk_path(self.scan, key)
        if p.exists():
            return np.fromfile(p, np.uint8).reshape(tuple(self.chunks))
        if p.with_suffix('.404').exists():
            return None
        raise FileNotFoundError(f'unplanned chunk {key}')

    def block(self, low, high):
        low = np.maximum(0, np.asarray(low, int)); high = np.minimum(self.shape, np.asarray(high, int))
        out = np.zeros(tuple(high - low), np.uint8)
        lo = low // self.chunks; hi = (high + self.chunks - 1) // self.chunks
        for z in range(lo[0], hi[0]):
            for y in range(lo[1], hi[1]):
                for x in range(lo[2], hi[2]):
                    a = self.get_chunk((z, y, x))
                    if a is None:
                        continue
                    origin = np.array((z, y, x)) * self.chunks; b = np.maximum(low, origin); e = np.minimum(high, origin + self.chunks)
                    out[tuple(slice(i, j) for i, j in zip(b - low, e - low))] = a[tuple(slice(i, j) for i, j in zip(b - origin, e - origin))]
        return out

    def sample(self, xyz):
        """Port of volume_sampling.Volume.sample (trilinear, mode nearest inside block), per 16x16 cell."""
        out = np.zeros(xyz.shape[:-1], np.float32)
        for y in range(0, xyz.shape[1], 16):
            for x in range(0, xyz.shape[2], 16):
                sub = xyz[:, y:y + 16, x:x + 16]
                pts = np.asarray(sub, np.float32).reshape(-1, 3)[:, ::-1]
                valid = np.isfinite(pts).all(1) & (pts >= 0).all(1) & (pts <= self.shape - 1).all(1)
                o = np.zeros(len(pts), np.float32)
                if valid.any():
                    p = pts[valid]; low = np.floor(p.min(0)).astype(int); high = np.minimum(self.shape, np.ceil(p.max(0)).astype(int) + 1)
                    a = self.block(low, high)
                    o[valid] = map_coordinates(a, (p - low.astype(np.float32)).T, output=np.float32, order=1, mode='nearest', prefilter=False)
                out[:, y:y + 16, x:x + 16] = o.reshape(sub.shape[:-1])
        return out


# ---------------------------------------------------------------- region pipeline
def region_dir(name):
    d = OUT / 'regions' / name; d.mkdir(parents=True, exist_ok=True); return d


def plan_region(c, box, threads=16):
    shift, (h, w) = c.region_grid(box)
    items = [(y, x) for y in range(0, h, 128) for x in range(0, w, 128)]
    keys = set()
    with ThreadPoolExecutor(threads) as pool:
        for k in pool.map(lambda it: tile_keys(c, shift, it[0], it[1], min(128, h - it[0]), min(128, w - it[1])), items):
            keys |= k
    return keys


def render_region(c, box, out, threads=16):
    shift, (h, w) = c.region_grid(box)
    vol = LocalVolume(c.scan, c.vshape, c.vchunks)
    slab = np.lib.format.open_memmap(out / 'hr-slab.npy', mode='w+', dtype=np.uint8, shape=(62, h, w))
    valid = np.zeros((h, w), bool)

    def one(it):
        y, x = it; hh, ww = min(128, h - y), min(128, w - x)
        xyz, n, good = c.tile_points(shift, y, x, hh, ww)
        coords = xyz[None] + n[None] * OFFS[:, None, None, None]
        coords[:, ~good] = -1
        data = np.rint(vol.sample(coords)).clip(0, 255).astype(np.uint8)
        good &= data.any(0)
        return y, x, data, good
    with ThreadPoolExecutor(threads) as pool:
        for y, x, data, good in pool.map(one, [(y, x) for y in range(0, h, 128) for x in range(0, w, 128)]):
            hh, ww = good.shape; slab[:, y:y + hh, x:x + ww] = data; valid[y:y + hh, x:x + ww] = good
    slab.flush(); del slab
    np.save(out / 'hr-valid.npy', valid)


def grid(n, tile=256, stride=128):
    a = list(range(0, max(1, n - tile + 1), stride)); last = max(0, n - tile)
    if a[-1] != last:
        a.append(last)
    return a


_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        import sys, torch
        sys.path.insert(0, str(ROOT / 'code/villa/ink-detection/optimized_inference'))
        from model_resnet3d_3d_decoder import load_model
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        _MODEL = load_model(str(CKPT), torch.device('cuda'), num_frames=62).model.eval()
    return _MODEL


def infer_region(c, out, batch=16):
    import torch, torch.nn.functional as F
    slab = np.load(out / 'hr-slab.npy', mmap_mode='r'); valid = np.load(out / 'hr-valid.npy')
    _, h, w = slab.shape
    net = model()
    weight = np.outer(np.hanning(256), np.hanning(256)).astype(np.float32); weight /= weight.sum()
    sums = np.zeros((h, w), np.float32); wts = np.zeros((h, w), np.float32)
    tiles = []
    for y in grid(h):
        for x in grid(w):
            hh, ww = min(256, h - y), min(256, w - x)
            if valid[y:y + hh, x:x + ww].any():
                tiles.append((y, x))
    t0 = time.time()
    for i in range(0, len(tiles), batch):
        b = tiles[i:i + batch]
        data = np.zeros((len(b), 62, 256, 256), np.uint8)
        for k, (y, x) in enumerate(b):
            hh, ww = min(256, h - y), min(256, w - x)
            data[k, :, :hh, :ww] = slab[:, y:y + hh, x:x + ww]
        if c.canonical_sign == -1:
            data = data[:, ::-1].copy()
        t = torch.from_numpy(data).cuda().float().clamp_max_(200).div_(200)
        with torch.inference_mode(), torch.autocast('cuda'):
            p = torch.sigmoid(net(t[:, None]))
        p = F.interpolate(p.float(), size=(256, 256), mode='bilinear', align_corners=False).cpu().numpy()[:, 0]
        for k, (y, x) in enumerate(b):
            hh, ww = min(256, h - y), min(256, w - x)
            wt = weight[:hh, :ww] * valid[y:y + hh, x:x + ww]
            sums[y:y + hh, x:x + ww] += p[k, :hh, :ww] * wt; wts[y:y + hh, x:x + ww] += wt
    prob = np.divide(sums, wts, out=np.zeros_like(sums), where=wts > 0)
    np.save(out / 'hr-prob.npy', prob.astype(np.float16)); np.save(out / 'hr-coverage.npy', wts > 0)
    raw = slab[30:34].max(0)
    np.save(out / 'hr-raw.npy', raw)
    return len(tiles), time.time() - t0


def remap_region(c, box, out):
    """Port of stream_approved_inference.sample_stripe on the whole region: support-normalised Gaussian
    (sigma=(ratio-1)/2), bilinear at LR pixel centres (i+.5)*ratio-.5."""
    prob = np.load(out / 'hr-prob.npy').astype(np.float32); cov = np.load(out / 'hr-coverage.npy')
    x0, y0, x1, y1 = box; lh, lw = y1 - y0, x1 - x0
    ratio = c.ratio; sigma = max(0, (ratio - 1) / 2)
    support = cov.astype(np.float32)
    q = gaussian_filter(prob * support, sigma, mode='nearest'); den = gaussian_filter(support, sigma, mode='nearest')
    q = np.divide(q, den, out=np.zeros_like(q), where=den > 0)
    yy = (np.arange(lh) + .5) * ratio - .5; xx = (np.arange(lw) + .5) * ratio - .5
    coords = np.meshgrid(yy, xx, indexing='ij')
    vals = map_coordinates(q, coords, order=1, mode='constant', cval=0, prefilter=False)
    ok = map_coordinates(support, coords, order=0, mode='constant', cval=0, prefilter=False) > 0
    teacher = np.rint(vals * 255).clip(0, 255).astype(np.uint8); teacher[~ok] = 0
    np.save(out / 'lr-teacher.npy', teacher); np.save(out / 'lr-valid.npy', ok)
    return teacher, ok
