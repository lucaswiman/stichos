"""Head-to-head: the handwriting agent's Greek letter classifier (ResNet-18, A_plain / B_curriculum; loaded
read-only from outputs/greek_htr/runs/*/model.pt, preprocessing copied from code/greek_htr/train.py) as a sliding
window over the wide 2um teacher windows, vs Luna's boxes vs Priyank's labels.
python cls_sliding.py RUN_LUNA [--angle A]  (RUN_LUNA: a probe run on one wide window; same frame is used)"""
import argparse, json, math
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image, ImageDraw, ImageFont
import hrlib, lunalib as L
import luna_run as R

S = 128; FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)


def load(run):
    c = torch.load(hrlib.ROOT / f'outputs/greek_htr/runs/{run}/model.pt', map_location='cpu', weights_only=False)
    m = torchvision.models.resnet18(); m.fc = nn.Linear(512, len(c['letters'])); m.load_state_dict(c['model'])
    return m.cuda().eval(), [str(l) for l in c['letters']]


@torch.no_grad()
def predict(models, x, tta):
    ps = []
    angs = (-40, -20, 0, 20, 40) if tta else (0,); scs = (0.9, 1.0, 1.1) if tta else (1.0,)
    for m in models:
        for ang in angs:
            for sc in scs:
                a = math.radians(ang); A = torch.tensor([[math.cos(a) / sc, -math.sin(a) / sc, 0], [math.sin(a) / sc, math.cos(a) / sc, 0]], device=x.device).expand(len(x), 2, 3)
                xx = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ps.append(F.softmax(m(((xx.repeat(1, 3, 1, 1)) - 0.45) / 0.25).float(), 1))
    return torch.stack(ps).mean(0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--thr', type=float, default=0.7)
    ap.add_argument('--tta', action='store_true'); a = ap.parse_args()
    od = hrlib.OUT / 'runs' / a.run; rec = json.loads((od / 'responses.jsonl').read_text().splitlines()[0])
    L.REGIONS_FILE = rec['regions']; L.DISPLAY = rec['display']; R.ANGLE = rec.get('angle'); R.NOGRID = True
    r = {x['name']: x for x in L.regions()}[rec['name']]; r['lr_pitch_um'] = 9
    P = R.prepare(r, L.thresholds(), None, 0, None, rec.get('deskew', False))
    img = (P['disp'] * P['vd']).astype(np.float32)   # display frame (same as Luna's image), [0,1] white ink
    H, W = img.shape
    lh = P['p'].shape[0]; px_per_lr = H / lh
    models, letters = zip(*[load(n) for n in ('A_plain', 'B_curriculum')]); letters = letters[0]; NOISE = len(letters) - 1
    dets = []
    for side_lr in (300, 420, 560):               # window side in LR px (~letter height x 1.5, letters 200-400 LR px)
        side = side_lr * px_per_lr; stride = side / 5
        boxes = [(cx, cy) for cy in np.arange(side / 2, H - side / 2 + 1, stride) for cx in np.arange(side / 2, W - side / 2 + 1, stride)]
        X = []
        for cx, cy in boxes:
            M = np.float32([[S / side, 0, S / 2 - cx * S / side], [0, S / side, S / 2 - cy * S / side]])
            X.append(cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
        X = torch.from_numpy(np.array(X)).float().unsqueeze(1).cuda()
        p = torch.cat([predict(models, X[i:i + 256], a.tta) for i in range(0, len(X), 256)]).cpu().numpy()
        for (cx, cy), q in zip(boxes, p):
            k = int(q.argmax())
            if k != NOISE and q[k] >= a.thr:
                h = side / 1.5
                dets.append(dict(letter=letters[k], p=float(q[k]), box=[cx - h / 2, cy - h / 2, cx + h / 2, cy + h / 2]))
    # NMS
    dets.sort(key=lambda d: -d['p']); keep = []
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
        return I / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I)
    for d in dets:
        if all(iou(d['box'], k['box']) < 0.2 for k in keep):
            keep.append(d)
    # label hit check: fraction of each detection box that is his ink
    C = np.asarray(Image.fromarray(P['C']).resize((W, H), Image.NEAREST))
    for d in keep:
        x0, y0, x1, y1 = [int(round(v)) for v in d['box']]; sub = C[max(0, y0):y1, max(0, x0):x1]
        d['his_ink_px'] = int((sub == 2).sum()); d['his_bg_px'] = int((sub == 1).sum())
    # side-by-side: his labels | Luna boxes | classifier detections
    base = np.stack([(img * 255).astype(np.uint8)] * 3, -1); base[~P['vd']] = (25, 25, 60)
    lab = base.astype(np.float32).copy(); lab[C == 2] = lab[C == 2] * .4 + np.array([255, 60, 60]) * .6; lab[C == 1] = lab[C == 1] * .6 + np.array([60, 120, 255]) * .4
    lu = Image.fromarray(base.copy()); d1 = ImageDraw.Draw(lu)
    for b in rec['response'].get('letters', []):
        x0, x1 = sorted((b['x0'] * W / 1000, b['x1'] * W / 1000)); y0, y1 = sorted((b['y0'] * H / 1000, b['y1'] * H / 1000))
        d1.rectangle([x0, y0, x1, y1], outline=(0, 220, 0), width=3); d1.text((x0, max(0, y0 - 24)), f"{b['letter']} {b['confidence']}", fill=(0, 220, 0), font=FONT)
    cl = Image.fromarray(base.copy()); d2 = ImageDraw.Draw(cl)
    for d in keep:
        d2.rectangle(d['box'], outline=(255, 200, 0), width=3); d2.text((d['box'][0], max(0, d['box'][1] - 24)), f"{d['letter']} {d['p']:.2f}", fill=(255, 200, 0), font=FONT)
    row = Image.new('RGB', (3 * W + 20, H + 30), 'white')
    row.paste(Image.fromarray(lab.astype(np.uint8)), (0, 30)); row.paste(lu, (W + 10, 30)); row.paste(cl, (2 * W + 20, 30))
    ImageDraw.Draw(row).text((4, 2), f"{rec['name'][:34]} | his labels | Luna (green) | classifier A+B ensemble, p>={a.thr}{' TTA' if a.tta else ''} (yellow)", fill='black', font=FONT)
    out = od / f'h2h_classifier{"_tta" if a.tta else ""}.png'; row.save(out)
    (od / f'classifier_dets{"_tta" if a.tta else ""}.json').write_text(json.dumps(keep, indent=1))
    print(out); print(len(keep), 'detections'); [print(d) for d in keep[:25]]


if __name__ == '__main__':
    main()
