"""Register and sample independent Paris 4 CT acquisitions at fixed review sites.

Each site has a site_id and native yx on segment 20230702185753, or xyz and
normal_xyz in acquisition 20260411134726. The default samples mesh depth zero.
An optional layer selects a published surface-stack layer, and explicit
depth_um takes precedence. Labels play no role in registration or extraction.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading

import numpy as np
import requests
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.signal import fftconvolve
import tifffile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/paris_visible'
OUTPUT = ROOT / 'outputs/foundation/paris_visible'
COARSE = '20260411134726'
FINE = '20260608103018'
PITCH = {COARSE: 2.4, FINE: 1.129}
SUPPORT = 192.0
DEPTH = np.linspace(-19.2, 19.2, 17)
FINE_DEPTH = np.linspace(-19.2, 19.2, 35)
sys.path.insert(0, str(ROOT / 'code/depthscan'))
from ds_lib import normals
from ds_vol import BKT, Vol


def catalogue():
    path = ROOT / 'data/oda_metadata_20261119/metadata.json'
    return json.loads(path.read_text())['samples']['PHercParis4']['volumes']


class LockedVolume(Vol):
    """Prevent neighboring sites from writing the same cached chunk concurrently."""

    def __init__(self, *args):
        super().__init__(*args)
        self.chunk_locks = [threading.Lock() for _ in range(257)]

    def _get(self, key):
        with self.chunk_locks[hash(key) % len(self.chunk_locks)]:
            super()._get(key)


def open_volume(entry, acquisition):
    base = f'PHercParis4/volumes/{entry["long_id"]}/0/'
    dest = DATA / acquisition
    dest.mkdir(parents=True, exist_ok=True)
    metadata = dest / '.zarray'
    if not metadata.exists():
        response = requests.get(BKT + base + '.zarray', timeout=30)
        response.raise_for_status()
        metadata.write_text(response.text)
    spec = json.loads(metadata.read_text())
    if spec['dtype'] != '|u1' or spec['chunks'] != [128] * 3 or spec['compressor'] is not None:
        raise ValueError(f'Unexpected native Zarr metadata for {acquisition}')
    cache = ROOT / 'data/s2_ct' if acquisition == COARSE else dest
    return LockedVolume(BKT + base, spec['shape'], 128, str(cache))


def transform(entries):
    edge, = [v for v in entries[FINE]['properties']['transforms'] if v['to_volume_id'] == COARSE]
    return np.linalg.inv(np.vstack([edge['transformation_matrix'], [0, 0, 0, 1]]))


def affine(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def mesh():
    directory = ROOT / 'data/s2_mesh'
    xyz = np.stack([tifffile.imread(directory / f'{a}.tif') for a in 'xyz'], axis=-1)
    valid = (xyz > 0).all(-1)
    scale = np.asarray(json.loads((directory / 'meta.json').read_text())['scale'])[::-1]
    return xyz, valid.astype(np.float32), normals(xyz, valid, sigma=1), scale


def interpolate(field, coord):
    return np.stack([map_coordinates(field[..., a], coord, order=1, prefilter=False)
                     for a in range(3)], axis=-1)


def frame(row, geometry):
    if 'xyz' in row:
        origin = np.asarray(row['xyz'], float)
        normal = np.asarray(row['normal_xyz'], float)
        tangent = np.asarray(row.get('x_axis_xyz', [0., 0., 1.]), float)
        if abs(np.dot(tangent, normal)) > .95 * np.linalg.norm(normal) * np.linalg.norm(tangent):
            tangent = np.array([1., 0., 0.])
    else:
        xyz, valid, normal_grid, scale = geometry
        uv = np.asarray(row['yx'], float) * scale
        neighborhood = (uv[:, None] + [[0, 0, 0], [0, -1, 1]])
        if (map_coordinates(valid, neighborhood, order=1, prefilter=False) < .999).any():
            raise ValueError('Invalid surface geometry')
        origin, left, right = interpolate(xyz, neighborhood)
        normal = interpolate(normal_grid, uv[:, None])[0].astype(float)
        tangent = (right - left).astype(float)
    nn = np.linalg.norm(normal)
    if nn == 0 or not np.isfinite(nn):
        raise ValueError('Invalid normal')
    normal /= nn
    tangent -= np.dot(tangent, normal) * normal
    tt = np.linalg.norm(tangent)
    if tt == 0:
        raise ValueError('Invalid tangent')
    tangent /= tt
    return origin, np.stack([normal, np.cross(tangent, normal), tangent])


def grid(origin, axes, depth, y, x):
    return origin + np.stack(np.meshgrid(depth, y, x, indexing='ij'), -1) @ axes / PITCH[COARSE]


class LocalVolume:
    def __init__(self, volume, low, high):
        low = np.floor(low).astype(int)[::-1]
        high = np.floor(high).astype(int)[::-1] + 2
        if (low < 0).any() or (high > volume.shape).any():
            raise ValueError('Requested region lies outside acquisition bounds')
        self.data, start = volume.box(low, high)
        self.xyz0 = start[::-1]
        chunks = np.asarray(self.data.shape) // volume.C
        self.chunk_size = volume.C
        self.present = np.empty(chunks, dtype=bool)
        for i in np.ndindex(*chunks):
            key = Path(volume.cache).joinpath(*(str(n) for n in start // volume.C + i))
            self.present[i] = key.exists()

    def sample(self, xyz):
        q = xyz - self.xyz0
        value = map_coordinates(self.data, np.moveaxis(q[..., ::-1], -1, 0), output=np.float32,
                                order=1, prefilter=False)
        return value

    def valid(self, xyz, nonzero=False):
        q = xyz - self.xyz0
        zyx = np.moveaxis(q[..., ::-1], -1, 0)
        if not nonzero and self.present.all():
            return ((zyx >= 0) & (zyx <= (np.asarray(self.data.shape) - 1).reshape(
                (3,) + (1,) * (xyz.ndim - 1)))).all(axis=0)
        # Test all contributing corners against chunk availability or the stricter nonzero criterion.
        start = np.floor(zyx).astype(np.int32)
        frac = zyx - start
        good = np.ones(xyz.shape[:-1], dtype=bool)
        for iz in range(2):
            for iy in range(2):
                for ix in range(2):
                    corner = np.asarray([iz, iy, ix])
                    indices = start + corner.reshape((3,) + (1,) * good.ndim)
                    inside = np.ones_like(good)
                    for axis, size in enumerate(self.data.shape):
                        inside &= (indices[axis] >= 0) & (indices[axis] < size)
                        indices[axis] = np.clip(indices[axis], 0, size - 1)
                    used = np.where(corner.reshape((3,) + (1,) * good.ndim), frac, 1 - frac).prod(0) > 1e-6
                    if nonzero:
                        present = self.data[tuple(indices)] > 0
                    else:
                        present = self.present[tuple(indices // self.chunk_size)]
                    good &= ~used | (inside & present)
        return good


STEP = 4.8
SEARCH = 4
TEMPLATE_HALF = 9
CONTEXT = 162.0
SHIFTS_UM = (-32., 32.)
OFFSETS = [(y, x) for y in (-CONTEXT, 0., CONTEXT) for x in (-CONTEXT, 0., CONTEXT) if y or x]
FIT = np.asarray([i for i, (y, x) in enumerate(OFFSETS) if y and x])
HOLDOUT = np.asarray([i for i, (y, x) in enumerate(OFFSETS) if not (y and x)])
MAX_RESIDUAL_UM = 6.
MIN_CORRELATION = .35


def matching_cost(ref, mov):
    # Remove low-frequency reconstruction contrast differences after matching both
    # scans on the same physical grid. Texture comes from the surrounding CT only.
    def highpass(a):
        return gaussian_filter(a, .65) - gaussian_filter(a, 2.3)
    ref = highpass(ref)
    mov = highpass(mov)
    margin = SEARCH
    template = ref[margin:-margin, margin:-margin, margin:-margin].copy()
    template -= template.mean()
    weight = np.ones(template.shape, dtype=np.float32)
    scale = np.linalg.norm(template)
    if scale < 1e-5:
        return np.full((2 * SEARCH + 1,) * 3, -1.)
    count = template.size
    mul = fftconvolve(mov, template[::-1, ::-1, ::-1], mode='valid')
    mean = fftconvolve(mov, weight, mode='valid')
    power = fftconvolve(mov ** 2, weight, mode='valid') - mean ** 2 / count
    return np.clip(mul / np.maximum(scale * np.sqrt(np.maximum(power, 0)), 1e-4), -1, 1)


def peak(score):
    i = np.asarray(np.unravel_index(np.argmax(score), score.shape))
    if (i == 0).any() or (i == np.asarray(score.shape) - 1).any():
        return None
    step = np.zeros(3)
    center = float(score[tuple(i)])
    for k in range(3):
        direction = np.eye(3, dtype=int)[k]
        left, right = float(score[tuple(i - direction)]), float(score[tuple(i + direction)])
        curvature = 2 * center - left - right
        step[k] = 0.5 * (right - left) / curvature if curvature > 0 else 0
    return (i.astype(float) + step - SEARCH) * STEP, center


def register(origin, axes, fixed, moving, m):
    r = np.arange(-TEMPLATE_HALF - SEARCH, TEMPLATE_HALF + SEARCH + 1) * STEP
    costs, indices = [], []
    for i, (y, x) in enumerate(OFFSETS):
        p = grid(origin, axes, r, r + y, r + x)
        q = affine(p, m)
        a, b = fixed.sample(p), moving.sample(q)
        if min((a > 0).mean(), (b > 0).mean()) < .95:
            continue
        costs.append(matching_cost(a, b))
        indices.append(i)
    fits = [c for c, i in zip(costs, indices) if i in FIT]
    if len(fits) < 3:
        return None, {'status': 'missing fit context', 'context_blocks': indices}
    fit = peak(np.mean(fits, axis=0))
    if fit is None:
        return None, {'status': 'fit touched search boundary', 'context_blocks': indices}
    shift, score = fit
    held = []
    estimate = shift / STEP + SEARCH
    for c, i in zip(costs, indices):
        if i not in HOLDOUT:
            continue
        read = peak(c)
        if read is None:
            continue
        move, independent_score = read
        held.append({'block': i, 'shift_um_dyx': move.tolist(), 'peak_ncc': independent_score,
                     'fitted_shift_ncc': float(map_coordinates(c, estimate[:, None],
                                                               order=1, prefilter=False)[0]),
                     'residual_um': float(np.linalg.norm(shift - move))})
    usable = [v['residual_um'] for v in held if v['peak_ncc'] >= MIN_CORRELATION]
    p90 = float(np.quantile(usable, .9)) if usable else None
    accepted = len(usable) >= 3 and score >= MIN_CORRELATION and p90 <= MAX_RESIDUAL_UM
    return shift if accepted else None, {
        'status': 'accepted' if accepted else 'held-out checks failed',
        'shift_um_dyx': shift.tolist(), 'fit_ncc': score, 'held_out': held,
        'eligible_held_out': len(usable), 'held_out_p90_um': p90, 'context_blocks': indices,
    }


def area_bin(patch, side=24):
    """Integrate each square native grid cell over its overlap with each target bin."""
    fine = np.linspace(-SUPPORT / 2, SUPPORT / 2, patch.shape[-1] + 1)
    coarse = np.linspace(-SUPPORT / 2, SUPPORT / 2, side + 1)
    overlap = np.minimum(coarse[1:, None], fine[None, 1:]) - np.maximum(coarse[:-1, None], fine[None, :-1])
    w = np.maximum(overlap, 0).astype(np.float32) / (SUPPORT / side)
    return (w @ patch) @ w.T


def xy_axis(side):
    return (np.arange(side) + .5) * SUPPORT / side - SUPPORT / 2


def boxes(orig, axes, a, b, m):
    margin = CONTEXT + (TEMPLATE_HALF + SEARCH) * STEP
    # The depth coordinate only needs the 62.4 µm search context.
    extent = grid(orig, axes, [-62.5, 62.5], [-margin, margin], [-margin, margin])
    xyz = extent.reshape(-1, 3)
    q = affine(xyz, m)
    return LocalVolume(a, xyz.min(0), xyz.max(0)), LocalVolume(b, q.min(0), q.max(0))


def sample_site(row, geometry, a, b, matrix, layer_map):
    origin, axes = frame(row, geometry)
    depth_offset = row.get('depth_um', 0.)
    if row.get('layer') is not None and 'depth_um' not in row:
        depth_offset = layer_map['sign'] * (row['layer'] - layer_map['zero_layer']) * PITCH[COARSE]
    origin = origin + depth_offset * axes[0] / PITCH[COARSE]
    info = {'site_id': str(row['site_id']), 'xyz_coarse': origin.tolist(),
            'tangent_frame_dyx': axes.tolist(), 'depth_offset_um': depth_offset,
            'xyz_fine_prior': affine(origin, matrix).tolist()}
    fixed, moving = boxes(origin, axes, a, b, matrix)
    shift, diagnostics = register(origin, axes, fixed, moving, matrix)
    info.update(diagnostics)
    if shift is None:
        return info, None
    delta = shift @ axes / PITCH[COARSE]
    u, v = xy_axis(80), xy_axis(170)
    coarse_xyz = grid(origin, axes, DEPTH, u, u)
    fine_xyz = affine(grid(origin + delta, axes, FINE_DEPTH, v, v), matrix)
    mid_xyz = affine(grid(origin + delta, axes, DEPTH, v, v), matrix)
    coarse = fixed.sample(coarse_xyz)
    fine = moving.sample(fine_xyz)
    same_depth_fine = moving.sample(mid_xyz)
    valid_coarse = fixed.valid(coarse_xyz)
    valid_fine = moving.valid(fine_xyz)
    valid_mid = moving.valid(mid_xyz)
    common = (area_bin(valid_coarse.astype(np.float32)) > .999999) & (area_bin(valid_mid.astype(np.float32)) > .999999)
    strict_coarse = fixed.valid(coarse_xyz, nonzero=True)
    strict_mid = moving.valid(mid_xyz, nonzero=True)
    strict = (area_bin(strict_coarse.astype(np.float32)) > .999999) & (area_bin(strict_mid.astype(np.float32)) > .999999)
    # The raw zero code also represents clipped intensities inside material.
    # Preserve these values while rejecting neighborhoods with only zeros.
    def has_nearby_ct(value, pitch):
        n = int(round(7.2 / pitch))
        return (maximum_filter(value, size=2 * n + 1) > 0).all()
    info.update(common_valid_fraction=float(common.mean()), strict_nonzero_fraction=float(strict.mean()),
                fine_valid_fraction=float(valid_fine.mean()))
    if not common.all() or not valid_fine.all() or not (
        has_nearby_ct(coarse, PITCH[COARSE]) and has_nearby_ct(fine, SUPPORT / 170)
    ):
        info['status'] = 'incomplete raw CT coverage'
        return info, None
    shifted = []
    for x_shift in SHIFTS_UM:
        query = affine(grid(origin + delta, axes, DEPTH, v, v + x_shift), matrix)
        scan = moving.sample(query)
        shifted.append(area_bin(scan) if moving.valid(query).all() and has_nearby_ct(scan, SUPPORT / 170)
                       else np.full((17, 24, 24), np.nan, np.float32))
    info['xyz_fine_refined'] = affine(origin + delta, matrix).tolist()
    return info, (np.stack([area_bin(coarse), area_bin(same_depth_fine)]), coarse, fine, common, strict, np.stack(shifted))


def calibration(geometry, source):
    volume = np.load(ROOT / 'data/crop_20230702185753_big/vol_y3584_x14336_12288.npy', mmap_mode='r')
    rng = np.random.default_rng(65)
    centers = np.stack([rng.integers(220, 11960, 20), rng.integers(220, 11960, 20)], axis=-1)
    planes = np.arange(32, 77, 4)
    offsets = np.arange(-8., 8.01, .5)
    aggregate = []
    for y, x in centers:
        xy = np.array([y + 3584, x + 14336])
        yy, xx = np.meshgrid(np.arange(-18, 19, 4), np.arange(-18, 19, 4), indexing='ij')
        uv = ((xy[:, None, None] + [yy, xx]) * geometry[3][:, None, None])
        if (map_coordinates(geometry[1], uv, order=1, prefilter=False) < .999).any():
            continue
        pos = interpolate(geometry[0], uv)
        axis = interpolate(geometry[2], uv)
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        dist = np.asarray([s * (planes[None] - 54 - offsets[:, None]) for s in (1, -1)])
        xyz = pos[None, None, None] + dist[..., None, None, None] * axis
        bounds = xyz.reshape(-1, 3)
        b = LocalVolume(source, bounds.min(0), bounds.max(0))
        predicted = b.sample(xyz)
        observed = volume[planes[:, None, None], y + yy, x + xx].astype(float)
        if (observed == 0).mean() > .05:
            continue
        a = observed - observed.mean()
        b = predicted - predicted.mean(axis=(2, 3, 4), keepdims=True)
        scores = (a * b).sum(axis=(2, 3, 4)) / (np.linalg.norm(a) * np.sqrt((b * b).sum(axis=(2, 3, 4))))
        if np.isfinite(scores).all():
            aggregate.append(scores)
    scores = np.asarray(aggregate)
    # Select the layer convention on a fixed fit half, report agreement on the independent half.
    fit_mean = scores[::2].mean(axis=0)
    sg, index = np.unravel_index(np.argmax(fit_mean), fit_mean.shape)
    held = scores[1::2]
    held_peaks = [int(np.unravel_index(np.argmax(s), s.shape)[1]) for s in held]
    return {'sign': (1, -1)[sg], 'zero_layer': 54 + float(offsets[index]),
            'fit_regions': len(scores[::2]), 'test_regions': len(held),
            'fit_mean_ncc': float(fit_mean[sg, index]), 'test_mean_ncc': float(held[:, sg, index].mean()),
            'test_min_ncc': float(held[:, sg, index].min()),
            'test_zero_layer_peaks': (54 + offsets[held_peaks]).tolist(),
            'test_correct_polarity': int(sum(np.unravel_index(np.argmax(s), s.shape)[0] == sg for s in held))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sites', type=Path, default=DATA / 'candidate_coordinates.json')
    p.add_argument('--patches', type=Path, default=DATA / 'registered_patches.npz')
    p.add_argument('--audit', type=Path, default=OUTPUT / 'registration.json')
    p.add_argument('--calibrate-only', action='store_true')
    p.add_argument('--jobs', default=5, type=int)
    args = p.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    entries = catalogue()
    a, b = (open_volume(entries[k], k) for k in (COARSE, FINE))
    m = transform(entries)
    geom = mesh()
    layer_path = OUTPUT / 'layer_calibration.json'
    if not layer_path.exists() or args.calibrate_only:
        layer_map = calibration(geom, a)
        layer_path.write_text(json.dumps(layer_map, indent=2) + '\n')
        print(layer_map, flush=True)
    else:
        layer_map = json.loads(layer_path.read_text())
    if args.calibrate_only:
        return
    rows = json.loads(args.sites.read_text())
    audits, stacks, native_coarse, native_fine, common_masks, nonzero_masks, shifts = [], [], [], [], [], [], []
    valid = np.zeros(len(rows), dtype=bool)

    def process(row):
        try:
            audit, result = sample_site(row, geom, a, b, m, layer_map)
        except ValueError as exc:
            audit, result = {'site_id': str(row['site_id']), 'status': str(exc)}, None
        print(audit['site_id'], audit['status'], audit.get('held_out_p90_um'), flush=True)
        return audit, result

    with ThreadPoolExecutor(args.jobs) as pool:
        for i, (audit, result) in enumerate(pool.map(process, rows)):
            audits.append(audit)
            if result is None:
                result = (np.full((2, 17, 24, 24), np.nan, np.float32),
                          np.full((17, 80, 80), np.nan, np.float32),
                          np.full((35, 170, 170), np.nan, np.float32),
                          np.zeros((17, 24, 24), bool), np.zeros((17, 24, 24), bool),
                          np.full((2, 17, 24, 24), np.nan, np.float32))
            else:
                valid[i] = True
            ct, coarse, fine, common, strict, shifted = result
            stacks.append(ct)
            # Preserve sub-count interpolation precision without doubling the archive size.
            native_coarse.append(coarse.astype(np.float16))
            native_fine.append(fine.astype(np.float16))
            common_masks.append(common)
            nonzero_masks.append(strict)
            shifts.append(shifted)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps({
        'acquisition_ids': [COARSE, FINE], 'source_pitch_um': [PITCH[COARSE], PITCH[FINE]],
        'url_roots': [a.url, b.url], 'coarse_xyz_to_fine_xyz': m.tolist(),
        'layer_calibration': layer_map, 'max_held_out_p90_um': MAX_RESIDUAL_UM,
        'min_block_ncc': MIN_CORRELATION, 'physical_lateral_support_um': SUPPORT,
        'context_yx_offsets_um': OFFSETS, 'fit_blocks': FIT.tolist(),
        'holdout_blocks': HOLDOUT.tolist(), 'rows': audits}, indent=2) + '\n')
    args.patches.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.patches, site_ids=np.asarray([str(row['site_id']) for row in rows]),
             acquisitions=np.asarray([COARSE, FINE]), source_pitch_um=np.array([PITCH[COARSE], PITCH[FINE]]),
             ct24=np.stack(stacks), native_coarse=np.stack(native_coarse), native_fine=np.stack(native_fine),
             depth_um=DEPTH, native_depth_coarse_um=DEPTH, native_depth_fine_um=FINE_DEPTH,
             lateral_support_um=SUPPORT, native_lateral_pitch_um=np.array([SUPPORT / 80, SUPPORT / 170]),
             valid=valid, common_valid24=np.stack(common_masks), strict_nonzero24=np.stack(nonzero_masks),
             shifted_fine_ct24=np.stack(shifts), shifted_fine_um=np.asarray(SHIFTS_UM))


if __name__ == '__main__':
    main()
