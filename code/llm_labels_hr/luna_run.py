"""Ask gpt-6-luna about whole regions of the regenerated 2um canonical teacher.
Designs:  a = accept/reject numbered A-ink components with the whole region in view
          b = draw boxes around letters (+ letter guesses)
Controls: --transform mirror|rot90|shuffle|noise
python luna_run.py --design a --split train --run train_a
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import hrlib, lunalib as L
sys.path.insert(0, str(hrlib.ROOT / 'code/llm_labels'))
INVERT = DESKEW = False
ANGLE = None
NOGRID = False
import llm  # noqa: E402  (no caching: prompt_cache_options explicit, no breakpoints; aborts on cached tokens)

llm.LEDGER = hrlib.OUT / 'llm_usage.jsonl'   # separate ledger for this task (cap check covers this task only)
COLORS = [(255, 60, 60), (60, 220, 60), (80, 160, 255), (255, 200, 0), (255, 80, 255), (0, 230, 230), (255, 140, 0), (180, 120, 255)]

INTRO = """You are helping read ink in X-ray CT scans of a carbonized Herculaneum papyrus scroll. The text is ancient Greek written in carbon ink, in capital (majuscule) letters such as Α Β Γ Δ Ε Ζ Η Θ Ι Κ Λ Μ Ν Ξ Ο Π Ρ Σ/Ϲ Τ Υ Φ Χ Ψ Ω, arranged in lines.
The image shows the output of an ink-detection neural network on a flattened patch of the papyrus surface about {mm_w:.0f} mm wide and {mm_h:.0f} mm tall: {colors}
A letter is typically 2-4 mm tall, i.e. roughly {px_lo:.0f}-{px_hi:.0f} pixels in this image, with strokes about a fifth of the letter height wide. {orient}
The detector also produces false positives that are NOT letters: roundish isolated blobs, smears that follow papyrus fibres, broad diffuse patches, cracks or sheet edges, and specks."""

PROMPT_A = INTRO + """
LEFT panel: the detector output. RIGHT panel: the same image with candidate ink regions outlined in colour and numbered.
For each numbered candidate decide whether the outlined region is (part of) a real written letter, judging its stroke shape and how it fits with neighbouring letters/lines:
  "letter" = it is a letter or a recognisable piece of one (a stroke, bowl, crossbar) consistent with the surrounding writing,
  "not_letter" = detector artefact (blob, smear, fibre streak, edge) with no letter-like stroke structure,
  "unsure" = cannot tell.
Return one entry for every number shown ({n} candidates, numbered 1 to {n}). Give a very short shape description (under 12 words) and, if it looks like a letter, your best guess of which letter (else empty string)."""

SCHEMA_A = {'type': 'object', 'properties': {'candidates': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'number': {'type': 'integer'}, 'shape': {'type': 'string'}, 'letter_guess': {'type': 'string'},
    'decision': {'type': 'string', 'enum': ['letter', 'not_letter', 'unsure']}, 'confidence': {'type': 'integer'}},
    'required': ['number', 'shape', 'letter_guess', 'decision', 'confidence'], 'additionalProperties': False}}},
    'required': ['candidates'], 'additionalProperties': False}

PROMPT_B = INTRO + """
Find every place where the white regions form a recognisable written letter. For each letter return a tight bounding box in normalised image coordinates (x0, y0, x1, y1, each an integer 0-1000, origin at the top-left, x to the right, y down; the thin grey grid lines are every 100 units), your guess of the letter, and a confidence 0-100.
Do NOT box blobs, smears or specks that do not have a letter shape. If no letters are visible, return an empty list. Also report how many text lines you can see (0 if none)."""

PROMPT_P = INTRO + """
Task: read the writing. List every Greek letter you can identify in the image. For each give which letter it is, a rough bounding box in normalised image coordinates (x0, y0, x1, y1, integers 0-1000, origin top-left, x right, y down) and a confidence 0-100. Only list shapes you actually recognise as letters. Also say how many text lines you see, which orientation the writing appears to be in, and give your best transcription of any sequence of adjacent letters (empty string if none)."""

SCHEMA_P = {'type': 'object', 'properties': {
    'text_lines_visible': {'type': 'integer'}, 'orientation': {'type': 'string'}, 'transcription': {'type': 'string'},
    'letters': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'letter': {'type': 'string'}, 'x0': {'type': 'integer'}, 'y0': {'type': 'integer'}, 'x1': {'type': 'integer'}, 'y1': {'type': 'integer'},
        'confidence': {'type': 'integer'}},
        'required': ['letter', 'x0', 'y0', 'x1', 'y1', 'confidence'], 'additionalProperties': False}}},
    'required': ['text_lines_visible', 'orientation', 'transcription', 'letters'], 'additionalProperties': False}

SCHEMA_B = {'type': 'object', 'properties': {
    'text_lines_visible': {'type': 'integer'},
    'letters': {'type': 'array', 'items': {'type': 'object', 'properties': {
        'x0': {'type': 'integer'}, 'y0': {'type': 'integer'}, 'x1': {'type': 'integer'}, 'y1': {'type': 'integer'},
        'letter_guess': {'type': 'string'}, 'confidence': {'type': 'integer'}},
        'required': ['x0', 'y0', 'x1', 'y1', 'letter_guess', 'confidence'], 'additionalProperties': False}}},
    'required': ['text_lines_visible', 'letters'], 'additionalProperties': False}


def noise_field(shape, seed, ref):
    """Smooth random field with the teacher's blob scale, matched to the teacher's value histogram."""
    rng = np.random.default_rng(seed)
    f = ndi.gaussian_filter(rng.standard_normal(shape), 25)
    order = np.argsort(f, axis=None); out = np.empty(f.size, np.float32)
    out[order] = np.quantile(ref.ravel(), np.linspace(0, 1, f.size)).astype(np.float32); return out.reshape(shape)


def estimate_line_angle(p, v, f=4):
    """Text-line orientation without the LLM: rotate the teacher map and maximise the variance of the
    support-normalised row projection profile (Radon-style). Returns degrees (ndi.rotate convention)."""
    pd = p[::f, ::f] * v[::f, ::f]; vd = v[::f, ::f].astype(np.float32)
    best = (-1, 0)
    for ang in range(0, 180, 2):
        rp = ndi.rotate(pd, ang, reshape=True, order=1); rv = ndi.rotate(vd, ang, reshape=True, order=1)
        n = rv.sum(1); ok = n > 0.3 * n.max()
        if ok.sum() < 5:
            continue
        prof = rp.sum(1)[ok] / n[ok]
        sc = prof.var()
        if sc > best[0]:
            best = (sc, ang)
    return best[1]


def rotate_all(P, ang):
    rot = lambda a, o: ndi.rotate(a, ang, reshape=True, order=o)
    P['p'] = rot(P['p'], 1); P['v'] = rot(P['v'].astype(np.uint8), 0) > 0; P['C'] = rot(P['C'], 0)
    P['disp'] = rot(P['disp'], 1); P['vd'] = rot(P['vd'].astype(np.uint8), 0) > 0
    return P


def prepare(r, th, transform, seed=0, comp_t=None, deskew=False):
    """Returns dict with LR teacher p, valid v, labels C (all in the *displayed* frame), A, comps, display gray."""
    p, v, C = L.load_region(r)
    lh, lw = p.shape
    W, H = int(lw * L.DISPLAY), int(lh * L.DISPLAY)
    disp = L.hr_display(r, (W, H)).astype(np.float32) / 255
    vd = np.asarray(Image.fromarray(v.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
    if transform in ('mirror', 'rot90'):
        f = L.TRANSFORMS[transform]
        p, v, C, disp, vd = (np.ascontiguousarray(f(a)) for a in (p, v, C, disp, vd))
    elif transform == 'shuffle':
        blk = max(32, min(lh, lw) // 6)
        p2, v2 = L.block_shuffle(np.stack([p, C.astype(np.float32)], -1), v, blk, seed)
        p, C = p2[..., 0], p2[..., 1].astype(np.uint8); v = v2
        h2, w2 = p.shape
        disp = np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize((int(w2 * L.DISPLAY), int(h2 * L.DISPLAY)), Image.BILINEAR)).astype(np.float32) / 255
        vd = np.asarray(Image.fromarray(v.astype(np.uint8) * 255).resize((disp.shape[1], disp.shape[0]), Image.NEAREST)) > 0
    elif transform == 'noise':
        p = noise_field(p.shape, seed, p[v] if v.any() else p); p[~v] = 0
        C = np.zeros_like(C)
        disp = np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize((disp.shape[1], disp.shape[0]), Image.BILINEAR)).astype(np.float32) / 255
    ang = 0
    if deskew:
        ang = ANGLE if ANGLE is not None else estimate_line_angle(p, v)
        Q = rotate_all(dict(p=p, v=v, C=C, disp=disp, vd=vd), ang)
        p, v, C, disp, vd = Q['p'], Q['v'], Q['C'], Q['disp'], Q['vd']
    A = L.label_A(p, v, th['t_lo'], th['t_hi'])
    if comp_t is None:
        lab, comps = L.components(A)
    else:
        lab, comps = L.components(np.where((p > comp_t) & v, 2, 0))
    return dict(angle=ang, comp_t=comp_t, p=p, v=v, C=C, A=A, lab=lab, comps=comps, disp=disp, vd=vd)


def scale_text(r, disp):
    mm_per_px = r['lr_pitch_um'] / 1000 / L.DISPLAY if 'lr_pitch_um' in r else 9.0 / 1000 / L.DISPLAY
    return dict(mm_w=disp.shape[1] * mm_per_px, mm_h=disp.shape[0] * mm_per_px, px_lo=2 / mm_per_px, px_hi=4 / mm_per_px)


def disp_rgb(P):
    a = (P['disp'] * 255).astype(np.uint8)
    if INVERT:
        g = np.stack([255 - a] * 3, -1); g[~P['vd']] = (200, 205, 235); return g
    return L.gray_rgb(a, P['vd'])


def render_a(P):
    g = disp_rgb(P)
    H, W = g.shape[:2]; o = g.copy()
    labd = np.asarray(Image.fromarray(P['lab'].astype(np.int32)).resize((W, H), Image.NEAREST))
    im = Image.fromarray(o); d = ImageDraw.Draw(im); boxes = []
    arr = np.asarray(im).copy()
    for n, c in enumerate(P['comps'], 1):
        m = labd == c['k']
        if not m.any():
            continue
        ol = ndi.binary_dilation(L.outline(m, 1), iterations=1)
        arr[ol] = COLORS[(n - 1) % len(COLORS)]
    im = Image.fromarray(arr); d = ImageDraw.Draw(im)
    for n, c in enumerate(P['comps'], 1):
        m = labd == c['k']
        if not m.any():
            continue
        yy, xx = np.nonzero(m); y0, x0 = yy.min(), xx.min()
        tx, ty = max(0, x0 - 22), max(0, y0 - 20)
        d.rectangle([tx, ty, tx + 8 + 11 * len(str(n)), ty + 20], fill=(0, 0, 0))
        d.text((tx + 3, ty), str(n), fill=COLORS[(n - 1) % len(COLORS)], font=L.FONT)
    sep = np.full((H, 12, 3), 255, np.uint8)
    return Image.fromarray(np.concatenate([g, sep, np.asarray(im)], 1))


def render_b(P):
    g = disp_rgb(P).copy()
    H, W = g.shape[:2]
    for k in (range(1, 10) if not NOGRID else []):
        row = g[int(H * k / 10)]; col = g[:, int(W * k / 10)]
        if INVERT:
            row[row.min(-1) > 100] = 170; col[col.min(-1) > 100] = 170
        else:
            row[row.max(-1) < 150] = 90; col[col.max(-1) < 150] = 90
    return Image.fromarray(g)


def ask(r, P, design, tag, img_path):
    st = scale_text(r, P['disp'])
    st['colors'] = ('DARK = predicted ink, WHITE/LIGHT GREY = no ink, PALE BLUE = outside the scanned surface.' if INVERT
                    else 'WHITE = predicted ink, BLACK = no ink, DARK BLUE = outside the scanned surface.')
    st['orient'] = ('The image has been rotated so that text lines should run roughly horizontally (it may still be upside down).' if DESKEW
                    else 'The patch may be rotated or mirrored, so text lines and letters can appear at any orientation.')
    if design == 'a':
        n = len(P['comps'])
        if n == 0:
            return dict(candidates=[]), None
        im = render_a(P); text = PROMPT_A.format(n=n, **st); schema = SCHEMA_A
    elif design == 'p':
        im = render_b(P); text = PROMPT_P.format(**st); schema = SCHEMA_P
    else:
        im = render_b(P); text = PROMPT_B.format(**st); schema = SCHEMA_B
    im.save(img_path)
    content = [{'type': 'input_text', 'text': text}, {'type': 'input_image', 'image_url': 'data:image/png;base64,' + L.b64png(im), 'detail': 'high'}]
    return llm.call(content, schema, tag=tag, max_output_tokens=8000, reasoning=ARGS.reasoning)


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument('--design', choices=['a', 'b', 'p'], required=True); ap.add_argument('--split', default='train'); ap.add_argument('--regions', default='regions.json'); ap.add_argument('--display', type=float, default=None); ap.add_argument('--deskew', action='store_true'); ap.add_argument('--invert', action='store_true'); ap.add_argument('--angle', type=float, default=None); ap.add_argument('--nogrid', action='store_true')
    ap.add_argument('--transform', default=None, choices=[None, 'mirror', 'rot90', 'shuffle', 'noise'])
    ap.add_argument('--run', required=True); ap.add_argument('--only', nargs='*'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--reasoning', default=None); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--comp-t', type=float, default=None)
    ARGS = a = ap.parse_args()
    th = L.thresholds()
    if a.display: L.DISPLAY = a.display
    global INVERT, DESKEW
    INVERT, DESKEW = a.invert, a.deskew
    global ANGLE, NOGRID
    ANGLE, NOGRID = a.angle, a.nogrid
    L.REGIONS_FILE = a.regions
    rr = [r for r in L.regions(a.split if a.split != 'all' else None) if (hrlib.OUT / 'regions' / r['name'] / 'lr-teacher.npy').exists()]
    if a.only:
        rr = [r for r in rr if any(s in r['name'] for s in a.only)]
    od = hrlib.OUT / 'runs' / a.run; (od / 'images').mkdir(parents=True, exist_ok=True)
    done = set()
    if (od / 'responses.jsonl').exists():
        done = {json.loads(l)['name'] for l in (od / 'responses.jsonl').read_text().splitlines()}
    meta = json.loads((hrlib.OUT / 'regions' / rr[0]['name'] / 'region.json').read_text()) if rr else {}

    def work(r):
        r = dict(r, **{k: v for k, v in json.loads((hrlib.OUT / 'regions' / r['name'] / 'region.json').read_text()).items() if k in ('lr_pitch',)})
        r['lr_pitch_um'] = r.get('lr_pitch', 9.0)
        P = prepare(r, th, a.transform, a.seed, a.comp_t, a.deskew)
        out, usage = ask(r, P, a.design, a.run, od / 'images' / f'{r["name"]}.png')
        return dict(name=r['name'], deskew=a.deskew, invert=a.invert, angle=P['angle'], display=L.DISPLAY, regions=a.regions, comp_t=a.comp_t, design=a.design, transform=a.transform, n_comps=len(P['comps']), response=out, usage=usage)
    todo = [r for r in rr if r['name'] not in done]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(od / 'responses.jsonl', 'a') as f:
        for rec in ex.map(work, todo):
            f.write(json.dumps(rec) + '\n'); f.flush()
            print(rec['name'], 'comps', rec['n_comps'], 'usage', rec['usage'] and {k: rec['usage'][k] for k in ('input', 'output', 'cached', 'usd')}, flush=True)
    print('done', len(todo), f'{time.time() - t0:.0f}s', 'task spend $%.4f' % llm.spent())


if __name__ == '__main__':
    main()
