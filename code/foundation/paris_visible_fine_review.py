"""Render registered native fine CT for the blinded Paris 4 review."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paris_visible_align import DATA, OUTPUT, FINE, PITCH, LocalVolume, catalogue, open_volume


DEST = DATA / 'fine_review'
ENFACE_UM = (-24., -16., -8., 0., 8., 16., 24.)
SIDE = 181
DEPTH = np.arange(-40, 41) * PITCH[FINE]
LATERAL = np.arange(-(SIDE // 2), SIDE // 2 + 1) * PITCH[FINE]
FONT = ImageFont.truetype('DejaVuSans.ttf', 14)
TITLE = ImageFont.truetype('DejaVuSans.ttf', 20)


def query(origin, basis, z, y, x):
    return origin + np.stack(np.meshgrid(z, y, x, indexing='ij'), -1) @ basis


def display(a, lo, hi):
    return Image.fromarray(np.uint8(np.clip((a - lo) * 255 / (hi - lo), 0, 255))).convert('RGB')


def cross(draw, x, y):
    for start, end in [((-12, 0), (-4, 0)), ((4, 0), (12, 0)), ((0, -12), (0, -4)), ((0, 4), (0, 12))]:
        draw.line((x + start[0], y + start[1], x + end[0], y + end[1]), fill='#55f0fe')


def plot(a, lo, hi, axes='surface'):
    img = display(a, lo, hi)
    canvas = Image.new('RGB', (SIDE, SIDE), '#1b1f25')
    y = (SIDE - img.height) // 2
    canvas.paste(img, (0, y))
    draw = ImageDraw.Draw(canvas)
    cross(draw, SIDE // 2, y + img.height // 2)
    if axes == 'surface':
        draw.line((9, SIDE - 12, 9 + round(40 / PITCH[FINE]), SIDE - 12), width=2, fill='white')
        draw.text((9, SIDE - 30), '40 µm', font=FONT, stroke_width=1, stroke_fill='black')
    return canvas


def panel_images(row, volume, linear):
    origin = np.asarray(row['xyz_fine_refined'])
    # Convert micrometer offsets in the fitted surface frame to fine-source voxels.
    basis = np.asarray(row['tangent_frame_dyx']) @ linear.T / PITCH['20260411134726']
    extent = query(origin, basis, DEPTH[[0, -1]], LATERAL[[0, -1]], LATERAL[[0, -1]]).reshape(-1, 3)
    local = LocalVolume(volume, extent.min(0), extent.max(0))
    enface = local.sample(query(origin, basis, ENFACE_UM, LATERAL, LATERAL))
    row_section = local.sample(query(origin, basis, DEPTH, [0.], LATERAL))[:, 0]
    col_section = local.sample(query(origin, basis, DEPTH, LATERAL, [0.]))[:, :, 0]
    positive = enface[enface > 0]
    lo, hi = np.percentile(positive, (1, 99.7))
    raw = [plot(a, lo, hi) for a in enface]
    # Array rows increase with positive mesh-normal depth.
    raw.extend([plot(row_section, lo, hi, 'section'), plot(col_section, lo, hi, 'section')])
    return raw, [float(lo), float(hi)]


def individual(site, images):
    cell_w, cell_h = SIDE + 8, SIDE + 23
    out = Image.new('RGB', (3 * cell_w + 8, 3 * cell_h + 37), '#1b1f25')
    d = ImageDraw.Draw(out)
    d.text((8, 6), f'{site}  ·  fine CT  ·  1.129 µm', font=TITLE)
    labels = [f'normal offset {z:+.0f} µm' for z in ENFACE_UM]
    labels.extend(['row line  ·  depth ↓', 'column line  ·  depth ↓'])
    for i, (im, text) in enumerate(zip(images, labels)):
        x, y = 8 + (i % 3) * cell_w, 32 + (i // 3) * cell_h
        out.paste(im, (x, y))
        d.text((x, y + SIDE + 2), text, font=FONT)
    return out


def board(records, path):
    columns = [2, 3, 4, 7, 8]
    x0 = 60
    dx, dy = SIDE + 5, SIDE + 10
    img = Image.new('RGB', (x0 + len(columns) * dx, 33 + len(records) * dy), '#1b1f25')
    d = ImageDraw.Draw(img)
    for col, text in enumerate(['−8 µm', '0 µm', '+8 µm', 'row line  ·  depth ↓', 'column line  ·  depth ↓']):
        d.text((x0 + col * dx, 8), text, font=FONT)
    for j, (site, panels) in enumerate(records):
        top = 33 + j * dy
        d.text((6, top + SIDE // 2 - 7), site, font=TITLE)
        if panels is None:
            d.text((x0, top + SIDE // 2), 'Site unavailable for this review', font=FONT)
            continue
        for i, col in enumerate(columns):
            img.paste(panels[col], (x0 + i * dx, top))
    img.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coordinates', type=Path, default=DATA / 'candidate_coordinates.json')
    p.add_argument('--registration', type=Path, default=OUTPUT / 'registration.json')
    p.add_argument('--output', type=Path, default=DEST)
    p.add_argument('--omit-first', type=int, default=10)
    args = p.parse_args()

    reg = json.loads(args.registration.read_text())
    coords = json.loads(args.coordinates.read_text())[args.omit_first:]
    lookup = {r['site_id']: r for r in reg['rows']}
    basis = np.asarray(reg['coarse_xyz_to_fine_xyz'])[:3, :3]
    volume = open_volume(catalogue()[FINE], FINE)
    sites_dir = args.output / 'sites'
    sites_dir.mkdir(parents=True, exist_ok=True)
    buffers, result = [], []
    for idx, coord in enumerate(coords):
        site = coord['site_id']
        row = lookup[site]
        images = None
        item = {'site_id': site, 'available': row['status'] == 'accepted'}
        if item['available']:
            images, window = panel_images(row, volume, basis)
            individual(site, images).save(sites_dir / f'{site}.png')
            item['image'] = f'sites/{site}.png'
            item['display_uint8_window'] = window
        buffers.append((site, images))
        result.append(item)
        if len(buffers) == 6 or idx == len(coords) - 1:
            name = f'board_{idx // 6 + 1:02d}.png'
            board(buffers, args.output / name)
            for r in result[-len(buffers):]:
                r['board'] = name
            buffers.clear()
    meta = {'acquisition': FINE, 'source_url': volume.url, 'source_pitch_um': PITCH[FINE],
            'lateral_pixel_um': PITCH[FINE], 'lateral_support_um': SIDE * PITCH[FINE],
            'section_depth_span_um': [float(DEPTH[0]), float(DEPTH[-1])],
            'section_depth_step_um': PITCH[FINE], 'depth_increases_down': True,
            'enface_depth_um': ENFACE_UM, 'rows': result}
    (args.output / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'{sum(r["available"] for r in result)} of {len(result)} sites rendered', flush=True)


if __name__ == '__main__':
    main()
