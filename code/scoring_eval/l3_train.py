"""Train a HybridInk (9um) from scratch on cached Studio train tiles; save checkpoints at given steps.
python l3_train.py --arm main|frac10|noise25|half --steps 3000 --ckpts 20,60,... [--bs 32]
"""
import sys, json, time, argparse, numpy as np, torch
from torch.nn import functional as F
from pathlib import Path
sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/llm_labels')
import teacher_model
R = Path('/home/lucaswiman/personal/scrollprize'); O = R / 'outputs/scoring_eval/L3'; C = O / 'cache'
FWD = list(range(16)) + [15]
HALF = [4, 5, 6, 7, 8, 9, 10, 11]   # half-depth arm: only the middle 8 of 16 planes

def planes(arm): return HALF if arm == 'half' else FWD

def loss_fn(z, y):  # z [B,1,H,W] logits, y [B,H,W] uint8 state
    z = z[:, 0].float(); m = (y > 0).float(); t = (y == 2).float(); ax = (1, 2)
    cnt = m.sum(ax); act = (cnt > 0).float()
    bce = (m * F.binary_cross_entropy_with_logits(z, t, reduction='none')).sum(ax) / cnt.clamp_min(1)
    p = z.sigmoid(); dice = 1 - (2 * (m * p * t).sum(ax) + 1) / ((m * p).sum(ax) + (m * t).sum(ax) + 1)
    return ((bce + dice) * .5 * act).sum() / act.sum().clamp_min(1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', default='main'); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--ckpts', default='20,60,150,400,900,1800,3000'); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--tag', default='')
    a = ap.parse_args(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    torch.backends.cudnn.benchmark = True
    import os; ct = np.load(os.environ.get('L3_CT', str(C / 'ct.npy')), mmap_mode='r'); lab = np.load(C / 'lab.npy'); N = len(lab)   # L3_CT: alternative (e.g. fibre-filtered) training tiles
    tiles = np.arange(N)
    # bitter-lesson options (2026-11-18): L3_EXCLUDE=0814|0841|0009B drops that scroll's tiles (leave-one-scroll-out); L3_EXTRA=<prefix> appends
    # tiles from <prefix>_ct.npy / <prefix>_lab.npy (Scroll 1 text labelled by the standard model's map, s1_tiles.py); L3_ONLY_EXTRA=1 trains on those alone
    ex = os.environ.get('L3_EXCLUDE', ''); extra = os.environ.get('L3_EXTRA', '')
    if ex:
        meta = json.load(open(C / 'meta.json')); key = lambda q: '0814' if '814' in q else '0841' if '841' in q else '0009B'; tiles = np.array([i for i in range(N) if key(meta[i][0]) != ex])
    if os.environ.get('L3_ONLY_EXTRA'): tiles = tiles[:0]
    if extra:
        ect = np.load(extra + '_ct.npy', mmap_mode='r'); elab = np.load(extra + '_lab.npy'); ct = np.concatenate([np.asarray(ct[tiles]), np.asarray(ect)]); lab = np.concatenate([lab[tiles], elab]); print('extra tiles', len(elab), 'base tiles', len(tiles), flush=True); tiles = np.arange(len(lab))
    if a.arm == 'frac10': tiles = np.random.default_rng(123).permutation(N)[:max(1, N // 10)]
    if a.arm == 'noise25':
        lab = lab.copy(); nz = (np.random.default_rng(321).random(lab.shape) < 0.25) & (lab > 0); lab[nz] = 3 - lab[nz]
    pl = planes(a.arm)
    # with L3_EXTRA the tiles are already one in-memory array in order: no second host copy (two copies plus the GPU copy ran out of memory, 2026-11-19)
    src = ct if (extra and not isinstance(ct, np.memmap)) else ct[tiles][..., :]
    ctg = torch.from_numpy(np.ascontiguousarray(src)).cuda(); del src, ct  # [T,512,512,16] uint8
    labg = torch.from_numpy(lab[tiles]).cuda()
    # candidate crops: stride 64 grid with >= 600 labelled px
    cand = []
    lb = (lab[tiles] > 0)
    for t in range(len(tiles)):
        for y in range(0, 512 - 128 + 1, 64):
            for x in range(0, 512 - 128 + 1, 64):
                if lb[t, y:y + 128, x:x + 128].sum() >= 600: cand.append((t, y, x))
    cand = np.array(cand); print('arm', a.arm, 'tiles', len(tiles), 'cands', len(cand), flush=True)
    model = teacher_model.HybridInk().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01, fused=True)
    ck = set(int(s) for s in a.ckpts.split(',')); od = O / 'ckpt' / (a.arm + a.tag); od.mkdir(parents=True, exist_ok=True)
    plg = torch.tensor(pl, device='cuda'); log = []; t0 = time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1, step / (0.03 * a.steps)) * (.1 + .9 * (1 + np.cos(np.pi * step / a.steps)) / 2)
        for g in opt.param_groups: g['lr'] = lr
        sel = cand[rng.integers(0, len(cand), a.bs)]
        xs, ys = [], []
        for t, y, x in sel:
            c = ctg[t, y:y + 128, x:x + 128].index_select(2, plg).permute(2, 0, 1); l = labg[t, y:y + 128, x:x + 128]
            k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2))
            c = torch.rot90(c, k, (1, 2)); l = torch.rot90(l, k, (0, 1))
            if fl: c = c.flip(2); l = l.flip(1)
            xs.append(c); ys.append(l)
        x = torch.stack(xs).float()[:, None]; y = torch.stack(ys)
        x = teacher_model.robust_mad(x)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model(x)
        loss = loss_fn(z, y)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
        if step % 25 == 0 or step in ck:
            log.append((step, float(loss), time.time() - t0)); print(step, f'{float(loss):.4f}', f'{time.time()-t0:.0f}s', flush=True)
        if step in ck: torch.save(dict(model=model.state_dict(), step=step, arm=a.arm, planes=pl), od / f'step{step:05d}.pt')
    json.dump(log, open(od / 'log.json', 'w'))

if __name__ == '__main__': main()
