"""Ask gpt-6-luna to keep / reject / mark-unsure candidate ink units (label set B).
python llm_label.py --split train --max-units 120 --prompt v1 --run train_v1
python llm_label.py --split holdout --prompt v2 --run holdout_v2
"""
import argparse, base64, io, json, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, HOLDOUT, train_subset
import units as U
import llm

PROMPTS = {}
PROMPTS['v1'] = """You are helping label ink in X-ray CT scans of a carbonized Herculaneum papyrus scroll (ancient Greek text written in carbon ink).
The image is a contact sheet of numbered candidate regions. Each row shows the same neighbourhood (about 5.4 mm square) of the flattened papyrus surface in three panels:
  LEFT: the CT image of the papyrus surface (mean of several planes at the surface). Papyrus fibres show as horizontal/vertical streaks; ink is often only faintly visible, sometimes as slightly brighter/smoother texture forming letter strokes. Black = outside the scanned surface.
  MIDDLE: the same CT image with the candidate region outlined in red.
  RIGHT: the prediction of an automatic ink detector (dark blue = no ink, orange/yellow/white = ink), with the same red outline.
Greek letters here are roughly a quarter to a half of a panel tall, written in lines with strokes a few percent of the panel wide. Real ink regions look like pieces of letters: strokes, curves, loops, letter-sized shapes arranged along text lines with gaps between letters and between lines.
The detector produces false positives: blobs that follow papyrus fibres or the edge of the surface, cracks, sheet boundaries, broad diffuse smears with no stroke structure, isolated specks, or large regions that fill the whole space between lines.
For each numbered candidate, decide whether the area INSIDE THE RED OUTLINE is genuine ink:
  "ink" = keep it as ink (letter-like stroke shape, consistent with neighbouring letters/lines, and/or supported by the CT),
  "background" = reject it (detector artefact, not a letter stroke),
  "unsure" = cannot tell.
Use the surrounding context (line structure, neighbouring letters) as well as the outlined shape. Give a very short reason (under 15 words) before each decision. Also give ink_likelihood, your probability (0-100) that the outlined area is genuine ink. Return one entry for every candidate number shown."""

FEWSHOT_TEXT = """
The FIRST image is a reference sheet from another part of the same scroll family, where an expert has already labelled the ground truth. Its rows show: CT | detector heatmap with outline | expert labels over the CT (green = expert painted ink, blue = expert painted background, uncoloured = not labelled). The caption of each reference row states what the expert decided for most of the outlined area. Study how the expert's ink relates to the detector heatmap, then judge the candidates in the SECOND image (same three-panel layout as described above, without expert labels)."""

PROMPTS['v2'] = PROMPTS['v1'] + """
Calibration notes: the detector is right most of the time, so only answer "background" when there is a clear artefact sign (fibre-aligned streak, sheet edge, crack, smear covering the gap between text lines, or no letter-like structure at all), and use "unsure" when the evidence is weak either way. A candidate may be only part of a letter, or a few joined letters; that is still "ink"."""

SCHEMA = {
    'type': 'object',
    'properties': {'candidates': {'type': 'array', 'items': {
        'type': 'object',
        'properties': {'number': {'type': 'integer'}, 'reason': {'type': 'string'},
                       'ink_likelihood': {'type': 'integer', 'description': '0-100'},
                       'decision': {'type': 'string', 'enum': ['ink', 'background', 'unsure']}},
        'required': ['number', 'reason', 'ink_likelihood', 'decision'], 'additionalProperties': False}}},
    'required': ['candidates'], 'additionalProperties': False}


def prepare(ids, th):
    mos, A, allunits = {}, {}, []
    for i in ids:
        m = U.Mosaic(i); a = np.stack([U.label_A(p.astype(np.float32), th['t_lo'], th['t_hi']) for p in m.p])
        mos[i], A[i] = m, a
        for j, u in enumerate(U.make_units(m, a)):
            c = np.asarray(m.labels[u['y0']:u['y1'], u['x0']:u['x1']])[u['mask']]
            u.update(mean_p=float(m.crop(m.p, u['y0'], u['x0'], max(u['y1'] - u['y0'], u['x1'] - u['x0']))[:u['y1'] - u['y0'], :u['x1'] - u['x0']][u['mask']].astype(np.float32).mean()),
                     id=i, uid=f'{i}|{j}', c_ink=int((c == 2).sum()), c_bg=int((c == 1).sum()))
            allunits.append(u)
    return mos, A, allunits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['train', 'holdout', 'fresh'], required=True)
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--max-units', type=int, default=0)
    ap.add_argument('--only-labeled', action='store_true', help='sample only units overlapping human labels')
    ap.add_argument('--per-sheet', type=int, default=6)
    ap.add_argument('--prompt', default='v1')
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--reasoning', default=None)
    ap.add_argument('--fewshot', default=None, help='train dataset id (outside the scored pool) for an expert-labelled reference sheet')
    ap.add_argument('--fewshot-n', type=int, default=6)
    a = ap.parse_args()
    th = U.thresholds()
    ids = a.datasets if a.split == 'fresh' else train_subset() if a.split == 'train' else [HOLDOUT]
    mos, A, allunits = prepare(ids, th)
    od = OUT / 'runs' / a.run; (od / 'sheets').mkdir(parents=True, exist_ok=True)
    with open(od / 'units.pkl', 'wb') as f:
        pickle.dump(allunits, f)
    pool = allunits
    if a.only_labeled:
        pool = [u for u in pool if u['c_ink'] + u['c_bg'] >= 50]
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(pool))
    if a.max_units:
        order = order[:a.max_units]
    chosen = [pool[k] for k in order]
    print('units total', len(allunits), 'chosen', len(chosen), flush=True)
    ref_b64 = None
    if a.fewshot:
        rm, ra, ru = prepare([a.fewshot], th)
        lab = [u for u in ru if u['c_ink'] + u['c_bg'] >= 500]
        pos = [u for u in lab if u['c_ink'] / (u['c_ink'] + u['c_bg']) >= .85]; neg = [u for u in lab if u['c_ink'] / (u['c_ink'] + u['c_bg']) <= .15]
        r2 = np.random.default_rng(123); pick = [pos[k] for k in r2.permutation(len(pos))[:a.fewshot_n // 2]] + [neg[k] for k in r2.permutation(len(neg))[:a.fewshot_n - a.fewshot_n // 2]]
        pick = [pick[k] for k in r2.permutation(len(pick))]
        ref = U.reference_sheet(rm[a.fewshot], ra[a.fewshot], pick, od / 'reference.png')
        buf = io.BytesIO(); ref.save(buf, format='PNG'); ref_b64 = base64.b64encode(buf.getvalue()).decode()
    batches = [chosen[s:s + a.per_sheet] for s in range(0, len(chosen), a.per_sheet)]

    def work(bi):
        batch = batches[bi]
        items = [(u['id'], u, n + 1) for n, u in enumerate(batch)]
        path = od / 'sheets' / f'sheet_{bi:04d}.png'
        sheet = U.contact_sheet(mos, A, items, path)
        buf = io.BytesIO(); sheet.save(buf, format='PNG')
        b64 = base64.b64encode(buf.getvalue()).decode()
        text = PROMPTS[a.prompt] + (FEWSHOT_TEXT if ref_b64 else '') + f'\nThere are {len(batch)} candidates, numbered 1 to {len(batch)}.'
        content = [{'type': 'input_text', 'text': text}]
        if ref_b64:
            content.append({'type': 'input_image', 'image_url': f'data:image/png;base64,{ref_b64}', 'detail': 'high'})
        content.append({'type': 'input_image', 'image_url': f'data:image/png;base64,{b64}', 'detail': 'high'})
        out, usage = llm.call(content, SCHEMA, tag=a.run, reasoning=a.reasoning)
        got = {c['number']: c for c in out['candidates']}
        recs = []
        for n, u in enumerate(batch):
            c = got.get(n + 1, {'decision': 'missing', 'reason': ''})
            recs.append(dict(uid=u['uid'], sheet=bi, number=n + 1, decision=c['decision'], reason=c['reason'], lik=c.get('ink_likelihood'),
                             c_ink=u['c_ink'], c_bg=u['c_bg'], area=u['area'], mean_p=u['mean_p']))
        return recs, usage

    t0 = time.time(); results = []
    with ThreadPoolExecutor(a.workers) as ex, open(od / 'decisions.jsonl', 'a') as f:
        for recs, usage in ex.map(work, range(len(batches))):
            for r in recs:
                f.write(json.dumps(r) + '\n')
            results += recs
    print('done', len(results), f'{time.time() - t0:.0f}s', 'spent so far $%.4f' % llm.spent(), flush=True)


if __name__ == '__main__':
    main()
