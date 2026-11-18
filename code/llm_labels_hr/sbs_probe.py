"""For letter-naming probe runs (design p/b): image Luna saw | his labels in the same frame | Luna's boxes + letters.
python sbs_probe.py RUN"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import hrlib, lunalib as L
import luna_run as R

run = sys.argv[1]; od = hrlib.OUT / 'runs' / run; (od / 'sbs').mkdir(exist_ok=True)
th = L.thresholds()
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
for l in (od / 'responses.jsonl').read_text().splitlines():
    rec = json.loads(l)
    L.REGIONS_FILE = rec.get('regions', 'regions.json'); L.DISPLAY = rec.get('display', L.DISPLAY); R.INVERT = rec.get('invert', False); R.ANGLE = rec.get('angle')
    r = {x['name']: x for x in L.regions()}[rec['name']]; r['lr_pitch_um'] = 9
    P = R.prepare(r, th, rec['transform'], 0, rec.get('comp_t'), rec.get('deskew', False))
    seen = Image.open(od / 'images' / f'{rec["name"]}.png').convert('RGB'); W, H = seen.size
    C = np.asarray(Image.fromarray(P['C']).resize((W, H), Image.NEAREST))
    lab = np.asarray(seen).astype(np.float32).copy()
    lab[C == 2] = lab[C == 2] * .4 + np.array([255, 60, 60]) * .6
    lab[C == 1] = lab[C == 1] * .6 + np.array([60, 120, 255]) * .4
    boxed = seen.copy(); d = ImageDraw.Draw(boxed)
    for b in rec['response'].get('letters', []):
        x0, x1 = sorted((b['x0'] * W / 1000, b['x1'] * W / 1000)); y0, y1 = sorted((b['y0'] * H / 1000, b['y1'] * H / 1000))
        d.rectangle([x0, y0, x1, y1], outline=(0, 200, 0), width=3)
        d.text((x0 + 2, max(0, y0 - 24)), f"{b.get('letter', b.get('letter_guess', ''))} {b['confidence']}", fill=(0, 160, 0), font=F)
    sep = Image.new('RGB', (10, H), 'white')
    row = Image.new('RGB', (3 * W + 20, H + 30), 'white')
    row.paste(seen, (0, 30)); row.paste(sep, (W, 30)); row.paste(Image.fromarray(lab.astype(np.uint8)), (W + 10, 30)); row.paste(boxed, (2 * W + 20, 30))
    resp = rec['response']
    ImageDraw.Draw(row).text((4, 2), f"{rec['name'][:40]} angle={rec.get('angle')} | labels | Luna: lines={resp.get('text_lines_visible')} tr='{resp.get('transcription', '')}'", fill='black', font=F)
    row.save(od / 'sbs' / f'{rec["name"]}.png')
print(od / 'sbs')
