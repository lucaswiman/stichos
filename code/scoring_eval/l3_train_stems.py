"""HybridInk with a separate FIRST LAYER per scroll and one shared body (user question 2026-11-19: "could we pretrain a first layer for each scroll?").
The first layer is DepthFusion (two 3x3x3 convolutions + attention over the 17 depth planes, 7,425 weights): the part that reads fine 3-D CT
texture and so the part most tied to one scan. Adaptation experiments on Scroll 1 showed that all useful (and all harmful) change happens there.
Here each training scroll (PHerc 0814, 0841, 0009B) gets its own copy, all starting from the same initial weights; everything after it (34.5M
weights) is shared. Otherwise identical to l3_train.py (same tiles, crops, loss, schedule, seed).
Saves, per checkpoint step, ordinary HybridInk state dicts that every existing tool can load:
  step<N>_stem0814.pt / _stem0841.pt / _stem0009B.pt   shared body + that scroll's first layer
  step<N>_stemmean.pt                                   shared body + the average of the first layers (the natural start for a new scroll)
--init PATH (a checkpoint of ssl_ctx.py): start the body and the first layers from label-free context-prediction pretraining; --freeze_stems keeps
the first layers as pretrained, so only the body learns ink and a scroll without labels (Scroll 1, 'S1' in the checkpoint) can be read with
its own pretrained first layer and the same body: saved as step<N>_stemS1.pt.
usage: l3_train_stems.py [--steps 1200] [--seed 0] [--tag ""] [--init PATH] [--freeze_stems]     env L3_EXCLUDE=<scroll> leaves one scroll out (two first layers)
-> outputs/scoring_eval/L3/ckpt/stems<tag>_s<seed>/"""
import sys, os, json, time, copy, argparse, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/llm_labels'); sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/scoring_eval')
import teacher_model, l3_train
from pathlib import Path
R = Path('/home/lucaswiman/personal/scrollprize'); O = R / 'outputs/scoring_eval/L3'; C = O / 'cache'
ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=1200); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--tag', default=''); ap.add_argument('--ckpts', default='1200'); ap.add_argument('--init', default=''); ap.add_argument('--freeze_stems', action='store_true'); a = ap.parse_args()
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); torch.backends.cudnn.benchmark = True
ct = np.load(C / 'ct.npy', mmap_mode='r'); lab = np.load(C / 'lab.npy'); meta = json.load(open(C / 'meta.json')); key = lambda q: '0814' if '814' in q else '0841' if '841' in q else '0009B'
ex = os.environ.get('L3_EXCLUDE', ''); SCR = [s for s in ('0814', '0841', '0009B') if s != ex]; tiles = np.array([i for i in range(len(lab)) if key(meta[i][0]) != ex]); sid = np.array([SCR.index(key(meta[i][0])) for i in tiles])
ctg = torch.from_numpy(np.ascontiguousarray(ct[tiles])).cuda(); labg = torch.from_numpy(lab[tiles]).cuda(); lb = lab[tiles] > 0; del ct
cand = np.array([(t, y, x) for t in range(len(tiles)) for y in range(0, 385, 64) for x in range(0, 385, 64) if lb[t, y:y + 128, x:x + 128].sum() >= 600]); print('scrolls', SCR, 'tiles', len(tiles), 'cands', len(cand), flush=True)
model = teacher_model.HybridInk().cuda(); stems = nn.ModuleList([copy.deepcopy(model.depth_fusion) for _ in SCR]).cuda(); EXTRA = {}
if a.init:
    ini = torch.load(a.init, map_location='cpu', weights_only=False); bd = {k: v for k, v in ini['body'].items() if 'task_heads' not in k}; print('init from', a.init, '| body keys loaded', len(bd), '| missing', model.load_state_dict(bd, strict=False).missing_keys[:3], flush=True)
    for i, sc in enumerate(SCR): stems[i].load_state_dict({k[len('depth_fusion.'):]: v for k, v in ini['stems'][sc].items()})
    EXTRA = {sc: sd_ for sc, sd_ in ini['stems'].items() if sc not in SCR}
if a.freeze_stems: [p_.requires_grad_(False) for p_ in stems.parameters()]
params = list(model.network.parameters()) + ([] if a.freeze_stems else list(stems.parameters()))
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=.01, fused=True); ck = set(int(s) for s in a.ckpts.split(',')); od = O / 'ckpt' / f'stems{a.tag}_s{a.seed}'; od.mkdir(parents=True, exist_ok=True); plg = torch.tensor(l3_train.FWD, device='cuda'); t0 = time.time()
def save(step):
    body = {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith('network.')}; sds = [{('depth_fusion.' + k): v.detach().cpu() for k, v in s.state_dict().items()} for s in stems]
    for s, sd in zip(SCR, sds): torch.save(dict(model={**body, **sd}, step=step), od / f'step{step:05d}_stem{s}.pt')
    torch.save(dict(model={**body, **{k: torch.stack([sd[k].float() for sd in sds]).mean(0) for k in sds[0]}}, step=step), od / f'step{step:05d}_stemmean.pt')
    for sc, sd_ in EXTRA.items(): torch.save(dict(model={**body, **sd_}, step=step), od / f'step{step:05d}_stem{sc}.pt')
for step in range(1, a.steps + 1):
    lr = a.lr * min(1, step / (0.03 * a.steps)) * (.1 + .9 * (1 + np.cos(np.pi * step / a.steps)) / 2)
    for g in opt.param_groups: g['lr'] = lr
    sel = cand[rng.integers(0, len(cand), a.bs)]; sel = sel[np.argsort(sid[sel[:, 0]], kind='stable')]; xs, ys = [], []
    for t, y, x in sel:
        c = ctg[t, y:y + 128, x:x + 128].index_select(2, plg).permute(2, 0, 1); l = labg[t, y:y + 128, x:x + 128]; k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2))
        c = torch.rot90(c, k, (1, 2)); l = torch.rot90(l, k, (0, 1))
        if fl: c = c.flip(2); l = l.flip(1)
        xs.append(c); ys.append(l)
    x = teacher_model.robust_mad(torch.stack(xs).float()[:, None]); y = torch.stack(ys); s_ = torch.from_numpy(sid[sel[:, 0]]).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16): z = model.network(torch.cat([stems[i](x[s_ == i]) for i in range(len(SCR)) if bool((s_ == i).any())]))
    loss = l3_train.loss_fn(z, y); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step()
    if step % 25 == 0 or step in ck: print(step, f'{float(loss):.4f}', f'{time.time() - t0:.0f}s', flush=True)
    if step in ck: save(step)
v = lambda s: torch.cat([p.detach().flatten().float() for p in s.parameters()]); print('first layers after training: distance between scrolls / size of one: ' + ', '.join(f'{SCR[i]}-{SCR[j]} {float((v(stems[i]) - v(stems[j])).norm() / v(stems[i]).norm()):.3f}' for i in range(len(SCR)) for j in range(i + 1, len(SCR))))
