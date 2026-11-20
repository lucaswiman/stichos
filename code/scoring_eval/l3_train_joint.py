"""Ink training on the three labelled scrolls AND label-free context prediction on all four scrolls (Scroll 1 included), at the same time,
through one shared body (2026-11-19; follows the user's questions about entangling two objectives in shared representations, per-scroll
first layers, and predicting the middle tile of a 3x3 block).
Every step: (a) the ordinary ink loss on 32 hand-labelled 128 px crops of PHerc 0814/0841/0009B (as l3_train.py), and (b) the context loss of
ssl_ctx.py on 6 blocks of 384 px (3x3 tiles, middle blanked, predict its 4 depth-group means) drawn evenly from the four scrolls. Both pass
through the same DepthFusion first layer(s) and the same encoder/decoder; the ink head and a 1x1 context head sit on the decoder.
  default        one first layer per scroll (0814, 0841, 0009B, S1). Scroll 1's first layer learns only from (b), so it must produce features the
                 shared body can use, and the ink head is then read through it.
  --shared_stem  one first layer for everything (control: is it the joint objective, or the per-scroll first layer, that matters?)
  --ctx W        weight of (b) (default 1; 0 reproduces l3_train_stems.py / l3_train.py)
usage: l3_train_joint.py [--steps 1200] [--seed 0] [--tag ""] [--ctx 1] [--shared_stem]
-> outputs/scoring_eval/L3/ckpt/joint<tag>_s<seed>/step01200_stem{S1,0814,0841,0009B,mean}.pt (ordinary HybridInk state dicts)"""
import sys, os, json, time, copy, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/llm_labels'); sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/scoring_eval')
import teacher_model, l3_train
from pathlib import Path
R = Path('/home/lucaswiman/personal/scrollprize'); O = R / 'outputs/scoring_eval/L3'; C = O / 'cache'; S = R / 'outputs/scorer_loss'
ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=1200); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--cbs', type=int, default=6)
ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--tag', default='')
ap.add_argument('--ctx', type=float, default=1.0); ap.add_argument('--shared_stem', action='store_true'); ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); torch.backends.cudnn.benchmark = True
SCR = ['0814', '0841', '0009B', 'S1']
ct = np.load(C / 'ct.npy', mmap_mode='r'); lab = np.load(C / 'lab.npy'); meta = json.load(open(C / 'meta.json'))
key = lambda q: '0814' if '814' in q else '0841' if '841' in q else '0009B'
tiles = np.arange(len(lab)); sid = np.array([SCR.index(key(meta[i][0])) for i in tiles])
ctg = torch.from_numpy(np.ascontiguousarray(ct)).cuda(); labg = torch.from_numpy(lab).cuda(); lb = lab > 0; del ct
cand = np.array([(t, y, x) for t in tiles for y in range(0, 385, 64) for x in range(0, 385, 64) if lb[t, y:y + 128, x:x + 128].sum() >= 600])
byscroll = {s: np.flatnonzero(sid == s) for s in range(3)}
regs = ['pilot'] + [f'pilot_r{k}' for k in range(2, 10)]; regs = regs[:2] if a.smoke else regs
S1 = [torch.from_numpy(np.load(S / r / 's1_ds4_16pl.npy')).cuda() for r in regs]; S1ok = [(x[::16, ::16].amax(-1) > 0).cpu().numpy() for x in S1]
plg = torch.tensor(l3_train.FWD, device='cuda')
print('labelled tiles', len(tiles), 'ink crops', len(cand), 'Scroll 1 regions', len(S1), '| first layers:', 'one shared' if a.shared_stem else 'one per scroll', '| context weight', a.ctx, flush=True)
def aug(c, l=None):
    k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2)); c = torch.rot90(c, k, (1, 2)); c = c.flip(2) if fl else c
    if l is None: return c
    l = torch.rot90(l, k, (0, 1)); return c, (l.flip(1) if fl else l)
def ctx_block(s):
    if s < 3: t = int(rng.choice(byscroll[s])); y, x = rng.integers(0, 129, 2); c = ctg[t, y:y + 384, x:x + 384]
    else:
        while True:
            r = int(rng.integers(len(S1))); y, x = rng.integers(0, 3072 - 384 + 1, 2)
            if S1ok[r][y // 16:(y + 384) // 16 + 1, x // 16:(x + 384) // 16 + 1].mean() > 0.98: break
        c = S1[r][y:y + 384, x:x + 384]
    return aug(c.index_select(2, plg).permute(2, 0, 1))
model = teacher_model.HybridInk().cuda(); net = model.network
stems = nn.ModuleList([copy.deepcopy(model.depth_fusion) for _ in range(1 if a.shared_stem else 4)]).cuda(); head = nn.Conv2d(32, 4, 1).cuda()
stem_of = (lambda s: 0) if a.shared_stem else (lambda s: s)
def through_stems(x, s_):
    if a.shared_stem: return stems[0](x)
    return torch.cat([stems[i](x[s_ == i]) for i in range(4) if bool((s_ == i).any())])
params = list(net.parameters()) + list(stems.parameters()) + list(head.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=.01, fused=True)
od = O / 'ckpt' / f'joint{a.tag}_s{a.seed}'; od.mkdir(parents=True, exist_ok=True); t0 = time.time(); steps = 4 if a.smoke else a.steps; run = np.zeros(4)
for step in range(1, steps + 1):
    lr = a.lr * min(1, step / (0.03 * steps)) * (.1 + .9 * (1 + np.cos(np.pi * step / steps)) / 2)
    for g in opt.param_groups: g['lr'] = lr
    sel = cand[rng.integers(0, len(cand), a.bs)]; sel = sel[np.argsort(sid[sel[:, 0]], kind='stable')]; xs, ys = [], []
    for t, y, x in sel:
        c, l = aug(ctg[t, y:y + 128, x:x + 128].index_select(2, plg).permute(2, 0, 1), labg[t, y:y + 128, x:x + 128]); xs.append(c); ys.append(l)
    x = teacher_model.robust_mad(torch.stack(xs).float()[:, None]); yl = torch.stack(ys); s_ = torch.from_numpy(sid[sel[:, 0]]).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16): z = net(through_stems(x, s_))
    l_ink = l3_train.loss_fn(z, yl); loss = l_ink; l_ctx = torch.zeros((), device='cuda'); cc = 0.0
    if a.ctx > 0:
        cs = np.sort(np.arange(a.cbs) % 4); xc = teacher_model.robust_mad(torch.stack([ctx_block(int(s)) for s in cs]).float()[:, None])
        tgt = xc[:, 0, :16, 128:256, 128:256].reshape(a.cbs, 4, 4, 128, 128).mean(2).clamp(-4, 4); xm = xc.clone(); xm[..., 128:256, 128:256] = 0
        with torch.autocast('cuda', dtype=torch.bfloat16): out = head(net.shared_decoder(net.shared_encoder(through_stems(xm, torch.from_numpy(cs).cuda()))))[..., 128:256, 128:256].float()
        l_ctx = F.smooth_l1_loss(out, tgt); loss = loss + a.ctx * l_ctx
        with torch.no_grad(): cc = float(torch.corrcoef(torch.stack([out.flatten(), tgt.flatten()]))[0, 1])
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step()
    run += [float(l_ink), float(l_ctx), cc, 1]
    if step % 25 == 0 or step == steps:
        print(step, f'ink loss {run[0] / run[3]:.4f} | context loss {run[1] / run[3]:.4f}, correlation with the hidden tile {run[2] / run[3]:+.3f} | {time.time() - t0:.0f}s', flush=True); run[:] = 0
body = {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith('network.')}
sds = {sc: {('depth_fusion.' + k): v.detach().cpu() for k, v in stems[stem_of(i)].state_dict().items()} for i, sc in enumerate(SCR)}
for sc, sd in sds.items(): torch.save(dict(model={**body, **sd}, step=steps), od / f'step{steps:05d}_stem{sc}.pt')
lab3 = [sds[s] for s in SCR[:3]]; torch.save(dict(model={**body, **{k: torch.stack([sd[k].float() for sd in lab3]).mean(0) for k in lab3[0]}}, step=steps), od / f'step{steps:05d}_stemmean.pt')
torch.save(head.state_dict(), od / f'step{steps:05d}_ctx_head.pt')
if not a.shared_stem:
    v = lambda sd: torch.cat([t.flatten().float() for t in sd.values()]); print('first layers after training: distance to Scroll 1 / size: ' + ', '.join(f'{s} {float((v(sds[s]) - v(sds["S1"])).norm() / v(sds["S1"]).norm()):.3f}' for s in SCR[:3]), flush=True)
print('saved', od, flush=True)
