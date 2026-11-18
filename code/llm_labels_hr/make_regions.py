"""Choose evaluation regions: label clusters (letters Priyank traced while viewing the canonical HR teacher)
plus a context margin. Writes outputs/llm_labels_hr/regions.json.
Split is by dataset (no dataset contributes to both train and eval)."""
import json, math
import numpy as np
from scipy import ndimage as ndi
import hrlib

MARGIN = 128   # LR px of context around each label cluster
CAP = 1500     # split clusters larger than this (LR px)
F = 8
# dataset -> (split, cluster indices to keep or None for all)
PLAN = {
    # ---- train (threshold picking + prompt design)
    'published-20250919130642-legacyuv20-v1-hr-r0006-0179-c0001-0131': ('train', None),
    'published-20250919130642-legacyuv20-v1-hr-r0179-0353-c0001-0131': ('train', None),
    'grown-9b-native-20260922-interior-s001-r01-legacyuv20-v1-hr-r0001-0118-c0045-0242': ('train', None),
    'grown-9b-native-20260923-30642-lamina-s003-legacyuv20-v1-hr-r0003-0233-c0003-0265': ('train', None),
    'grown-9b-native-20260922-30642-gap-s001-legacyuv20-v1-hr-r0001-0259-c0050-0246': ('train', [1]),
    '814-wide-20260908-004-approved-r000004': ('train', None),
    'full-814-native-acw-20260921-w040': ('train', [1, 9]),
    'full-841-native-acw-20260921-w075': ('train', [7]),
    # ---- eval (held out)
    '841-expanded-layer-03-approved-r000001': ('eval', None),          # Priyank's fixed holdout
    '814-wide-20260908-032-approved-r000001': ('eval', None),          # previous pilot "fresh" set
    '841-more-20260907-113-approved-r000001': ('eval', None),          # previous pilot "fresh" set
    '9b-more-20260907-005-approved-r000007': ('eval', None),           # previous pilot "fresh" set
    'full-814-native-acw-20260921-w019': ('eval', None),               # previous pilot "fresh" set
    'full-814-native-acw-20260921-w030': ('eval', [4]),
    'published-20250919130642-legacyuv20-v1-hr-r0006-0179-c0131-0261': ('eval', None),
    'published-20250919130642-legacyuv20-v1-hr-r0179-0353-c0131-0261': ('eval', None),
    'grown-9b-native-20260922-interior-s001-r01-legacyuv20-v1-hr-r0118-0236-c0045-0242': ('eval', None),
}


def clusters(L):
    h, w = L.shape; H, W = h // F, w // F
    a = np.asarray(L[:H * F, :W * F]).reshape(H, F, W, F)
    ink = (a == 2).any((1, 3)); bg = (a == 1).any((1, 3))
    lab, n = ndi.label(ndi.binary_dilation(ink | bg, iterations=12))
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        if (ink[sl] & (lab[sl] == k)).sum() < 20:
            continue
        out.append((sl[1].start * F, sl[0].start * F, sl[1].stop * F, sl[0].stop * F))
    return out


def main():
    regions = []
    for ds, (split, keep) in PLAN.items():
        c = hrlib.Contract(ds); L = c.labels(); h, w = L.shape
        cl = clusters(L)
        for ci, (x0, y0, x1, y1) in enumerate(cl):
            if keep is not None and ci not in keep:
                continue
            x0, y0, x1, y1 = max(0, x0 - MARGIN), max(0, y0 - MARGIN), min(w, x1 + MARGIN), min(h, y1 + MARGIN)
            nx, ny = math.ceil((x1 - x0) / CAP), math.ceil((y1 - y0) / CAP)
            xs = np.linspace(x0, x1, nx + 1).astype(int); ys = np.linspace(y0, y1, ny + 1).astype(int)
            for a in range(ny):
                for b in range(nx):
                    box = [int(xs[b]), int(ys[a]), int(xs[b + 1]), int(ys[a + 1])]
                    sub = np.asarray(L[box[1]:box[3], box[0]:box[2]])
                    ni, nb = int((sub == 2).sum()), int((sub == 1).sum())
                    if ni < 2000:
                        continue
                    hh, hw = math.ceil((box[3] - box[1]) * c.ratio), math.ceil((box[2] - box[0]) * c.ratio)
                    regions.append(dict(name=f'{ds}_c{ci}{"_%d%d" % (a, b) if nx * ny > 1 else ""}', dataset=ds, scroll=c.scroll,
                                        category=c.category, split=split, box=box, lr_px=(box[2] - box[0]) * (box[3] - box[1]),
                                        hr_shape=[hh, hw], ink=ni, bg=nb))
    tot = sum(r['hr_shape'][0] * r['hr_shape'][1] for r in regions)
    for r in regions:
        print(r['split'], r['scroll'], r['name'], r['box'], r['hr_shape'], r['ink'], r['bg'])
    print(len(regions), 'regions; HR Mpx', tot / 1e6, 'ink', sum(r['ink'] for r in regions), 'bg', sum(r['bg'] for r in regions))
    for s in ('train', 'eval'):
        rr = [r for r in regions if r['split'] == s]
        print(s, len(rr), 'ink', sum(r['ink'] for r in rr), 'bg', sum(r['bg'] for r in rr), {k: sum(r['scroll'] == k for r in rr) for k in ('PHerc0814', 'PHerc0841', 'PHerc0009B')})
    (hrlib.OUT / 'regions.json').write_text(json.dumps(regions, indent=1))


if __name__ == '__main__':
    main()
