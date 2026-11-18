"""Run the villa-recipe 9um teacher on prepared 512px CT tiles with neighbor context, stride-64 Hann blending.

Usage: python run_teacher.py --ckpt PATH [--ckpt PATH ...] --variant fwd --name NAME --datasets id1 id2 ... [--tta]
Output: OUT/teacher/NAME/<id>.npy float16 [N,512,512]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, load_dataset, train_subset, HOLDOUT
import teacher_model

VARIANTS = {
    'fwd': list(range(16)) + [15],          # stored order (offsets -8..7), pad last
    'rev': ([15] + list(range(16)))[::-1],  # reversed, offsets +8..-8 with +7 duplicated
    'fwd_pre': [0] + list(range(16)),
    'rev_pre': (list(range(16)) + [15])[::-1],
}
CTX = 64


def region(tiles, ct, lookup, k):
    """[640,640,16] uint8 around tile k, neighbors where prepared, else reflect of the center tile."""
    y, x = tiles[k]
    base = np.pad(np.asarray(ct[k]), ((CTX, CTX), (CTX, CTX), (0, 0)), mode='reflect')
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            j = lookup.get((int(y) + 512 * dy, int(x) + 512 * dx))
            if j is None:
                continue
            ys = slice(max(0, CTX + 512 * dy), min(640, CTX + 512 * dy + 512))
            xs = slice(max(0, CTX + 512 * dx), min(640, CTX + 512 * dx + 512))
            sy = slice(ys.start - (CTX + 512 * dy), ys.stop - (CTX + 512 * dy))
            sx = slice(xs.start - (CTX + 512 * dx), xs.stop - (CTX + 512 * dx))
            base[ys, xs] = ct[j][sy, sx]
    return base


def hann(n=128):
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w).astype(np.float32)


@torch.inference_mode()
def predict_tile(models, reg, planes, tta, bs=81):
    W = torch.from_numpy(hann()).cuda()
    vol = torch.from_numpy(reg[:, :, planes]).cuda().permute(2, 0, 1).float()  # [17,640,640]
    pos = [(a, b) for a in range(0, 640 - 128 + 1, 64) for b in range(0, 640 - 128 + 1, 64)]
    crops = torch.stack([vol[:, a:a + 128, b:b + 128] for a, b in pos])[:, None]  # [81,1,17,128,128]
    crops = teacher_model.robust_mad(crops)
    acc = torch.zeros(640, 640, device='cuda'); wsum = torch.zeros(640, 640, device='cuda')
    probs = torch.zeros(len(pos), 128, 128, device='cuda')
    flips = [None, (-1,), (-2,), (-2, -1)] if tta else [None]
    for m in models:
        for f in flips:
            x = crops if f is None else crops.flip(f)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = m(x)[:, 0].float()
            if f is not None:
                z = z.flip(list(f))  # same trailing spatial dims as the input crops
            probs += z.sigmoid()
    probs /= len(models) * len(flips)
    for (a, b), p in zip(pos, probs):
        acc[a:a + 128, b:b + 128] += p * W; wsum[a:a + 128, b:b + 128] += W
    out = (acc / wsum.clamp_min(1e-6))[CTX:CTX + 512, CTX:CTX + 512]
    return out.cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', action='append', required=True)
    ap.add_argument('--variant', default='fwd')
    ap.add_argument('--name', required=True)
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--train-subset', action='store_true')
    ap.add_argument('--holdout', action='store_true')
    ap.add_argument('--tta', action='store_true')
    a = ap.parse_args()
    ids = list(a.datasets or [])
    if a.train_subset:
        ids += train_subset()
    if a.holdout:
        ids.append(HOLDOUT)
    models = [teacher_model.load(c) for c in a.ckpt]
    planes = VARIANTS[a.variant]
    od = OUT / 'teacher' / a.name; od.mkdir(parents=True, exist_ok=True)
    for i in ids:
        f = od / f'{i}.npy'
        if f.exists():
            continue
        t0 = time.time()
        tiles, ct, _ = load_dataset(i)
        lookup = {(int(y), int(x)): k for k, (y, x) in enumerate(tiles)}
        out = np.stack([predict_tile(models, region(tiles, ct, lookup, k), planes, a.tta) for k in range(len(tiles))])
        np.save(f, out)
        print('DONE', i, len(tiles), f'{time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
