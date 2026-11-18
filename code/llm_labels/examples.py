"""Example images: Luna right / wrong / unsure on labelled units, rendered with the expert-label panel.
python examples.py RUN
"""
import sys, json, pickle
from pathlib import Path
import numpy as np
from PIL import ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT
import units as U

run = sys.argv[1]
od = OUT / 'runs' / run
allunits = {u['uid']: u for u in pickle.load(open(od / 'units.pkl', 'rb'))}
recs = [json.loads(l) for l in (od / 'decisions.jsonl').read_text().splitlines()]
th = U.thresholds()
cats = {'right': [], 'wrong': [], 'unsure': []}
for r in recs:
    n = r['c_ink'] + r['c_bg']
    if n < 200:
        continue
    f = r['c_ink'] / n
    truth = 'ink' if f >= .6 else 'background' if f <= .4 else None
    if truth is None and r['decision'] != 'unsure':
        continue
    if r['decision'] == 'unsure':
        cats['unsure'].append(r)
    elif r['decision'] == truth:
        cats['right'].append(r)
    else:
        cats['wrong'].append(r)
mos = {}
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
for cat, rs in cats.items():
    rs = sorted(rs, key=lambda r: -(r['c_ink'] + r['c_bg']))[:4]
    if not rs:
        continue
    rows = []
    for k, r in enumerate(rs):
        u = allunits[r['uid']]
        if u['id'] not in mos:
            m = U.Mosaic(u['id']); A = np.stack([U.label_A(p.astype(np.float32), th['t_lo'], th['t_hi']) for p in m.p]); mos[u['id']] = (m, A)
        m, A = mos[u['id']]
        img = U.render_reference(m, A, u, k + 1)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, img.width, 28], fill='white')
        d.text((6, 6), f"Luna: {r['decision'].upper()} - \"{r['reason'][:80]}\" | expert ink {100 * r['c_ink'] / (r['c_ink'] + r['c_bg']):.0f}%", fill='black', font=font)
        rows.append(img)
    from PIL import Image
    W = max(x.width for x in rows); H = sum(x.height + 8 for x in rows)
    sheet = Image.new('RGB', (W, H), 'white'); y = 0
    for x in rows:
        sheet.paste(x, (0, y)); y += x.height + 8
    p = od / f'examples_{cat}.png'; sheet.save(p); print(cat, len(cats[cat]), p)
