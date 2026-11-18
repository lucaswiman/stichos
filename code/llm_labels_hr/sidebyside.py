"""prediction | his labels | Luna's decisions (design a) side-by-side, per region.
python sidebyside.py RUN [name-substr ...]"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import hrlib, lunalib as L
from luna_run import prepare

run = sys.argv[1]; only = sys.argv[2:]
od = hrlib.OUT / 'runs' / run; (od / 'sbs').mkdir(exist_ok=True)
th = L.thresholds(); byname = {r['name']: r for r in L.regions()}
COL = {'letter': (40, 220, 40), 'not_letter': (255, 50, 50), 'unsure': (255, 210, 0), 'missing': (150, 150, 150)}
for l in (od / 'responses.jsonl').read_text().splitlines():
    rec = json.loads(l)
    if only and not any(s in rec['name'] for s in only):
        continue
    P = prepare(byname[rec['name']], th, rec['transform'], 0, rec.get('comp_t'))
    p, v, C, lab = P['p'], P['v'], P['C'], P['lab']
    g = np.stack([(p * 255).astype(np.uint8)] * 3, -1); g[~v] = (25, 25, 60)
    labimg = g.astype(np.float32).copy()
    labimg[C == 2] = labimg[C == 2] * .4 + np.array([255, 60, 60]) * .6
    labimg[C == 1] = labimg[C == 1] * .5 + np.array([60, 120, 255]) * .5
    luna = g.astype(np.float32) * .6
    got = {c['number']: c for c in rec['response'].get('candidates', [])}
    for n, c in enumerate(P['comps'], 1):
        m = lab == c['k']; d = got.get(n, {}).get('decision', 'missing')
        luna[m] = luna[m] * .3 + np.array(COL[d]) * .7
    sep = np.full((g.shape[0], 10, 3), 255, np.uint8)
    row = np.concatenate([g, sep, labimg.astype(np.uint8), sep, luna.astype(np.uint8)], 1)
    im = Image.fromarray(row); im = im.resize((int(im.width * .45), int(im.height * .45)), Image.BILINEAR)
    canvas = Image.new('RGB', (im.width, im.height + 26), 'white'); canvas.paste(im, (0, 26))
    ImageDraw.Draw(canvas).text((4, 4), f'{rec["name"][-60:]} {rec["transform"] or ""} | 2um teacher | labels (red ink, blue bg) | Luna: green=letter red=not_letter yellow=unsure', fill='black', font=L.FONT)
    canvas.save(od / 'sbs' / f'{rec["name"]}.png')
print(od / 'sbs')
