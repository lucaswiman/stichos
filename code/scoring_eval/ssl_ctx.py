"""Label-free pretraining by context prediction, with a separate first layer per scroll (user idea, 2026-11-19: "take the outer slices of a
3x3 square of slices and predict the middle slice, then adapt that to identifying ink").
A 'slice' is one ink-model input, a 128 x 128 px tile of 17 depth planes. The network sees a 384 x 384 block (3 x 3 tiles) with the middle tile
blanked and must predict the middle tile's CT, as the mean of each of four depth groups (planes 0-3, 4-7, 8-11, 12-15), [4,128,128].
Same architecture as the ink model (DepthFusion first layer -> shared 2-D encoder/decoder) with one extra 1x1 output layer (32 -> 4 channels).
Each scroll (PHerc 0814, 0841, 0009B and Scroll 1) has its own first layer; the body is shared. No ink labels are used, so Scroll 1 takes part
on the same terms as the labelled scrolls. Afterwards l3_train_stems.py --init <this> --freeze_stems teaches the body ink on the three
labelled scrolls through the frozen first layers, and Scroll 1 is read with its own first layer and that body.
usage: ssl_ctx.py [--steps 1000] [--bs 6] [--seed 0] [--tag ""] [--shared]   (--shared: one first layer for all scrolls, as a control)
-> outputs/scoring_eval/L3/ckpt/ssl<tag>_s<seed>/step<N>.pt = dict(body={network.*}, stems={scroll: {depth_fusion.*}}, ctx_head)"""
import sys, os, json, time, copy, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/llm_labels'); sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/scoring_eval')
import teacher_model, l3_train
from pathlib import Path
R = Path('/home/lucaswiman/personal/scrollprize'); O = R / 'outputs/scoring_eval/L3'; C = O / 'cache'; S = R / 'outputs/scorer_loss'
ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=1000); ap.add_argument('--bs', type=int, default=6); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--tag', default=''); ap.add_argument('--shared', action='store_true'); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); torch.backends.cudnn.benchmark = True; SCR = ['0814', '0841', '0009B', 'S1']
meta = json.load(open(C / 'meta.json')); key = lambda q: '0814' if '814' in q else '0841' if '841' in q else '0009B'; ct = np.load(C / 'ct.npy', mmap_mode='r'); ids = {s: [i for i in range(len(meta)) if key(meta[i][0]) == s] for s in SCR[:3]}
if a.smoke: ids = {s: v[:20] for s, v in ids.items()}
SRC = {s: torch.from_numpy(np.stack([np.asarray(ct[i]) for i in v])).cuda() for s, v in ids.items()}       # [n,512,512,16] uint8 per scroll
regs = ['pilot'] + [f'pilot_r{k}' for k in range(2, 10)]; regs = regs[:2] if a.smoke else regs
S1 = [torch.from_numpy(np.load(S / r / 's1_ds4_16pl.npy')).cuda() for r in regs]; S1ok = [(x[::16, ::16].amax(-1) > 0).cpu().numpy() for x in S1]
plg = torch.tensor(l3_train.FWD, device='cuda'); print('tiles per scroll', {s: len(v) for s, v in ids.items()}, 'Scroll 1 regions', len(S1), flush=True)
def sample(s):
    if s < 3: T = SRC[SCR[s]]; t = int(rng.integers(len(T))); y, x = rng.integers(0, 129, 2); c = T[t, y:y + 384, x:x + 384]
    else:
        while True:
            r = int(rng.integers(len(S1))); y, x = rng.integers(0, 3072 - 384 + 1, 2)
            if S1ok[r][y // 16:(y + 384) // 16 + 1, x // 16:(x + 384) // 16 + 1].mean() > 0.98: break
        c = S1[r][y:y + 384, x:x + 384]
    c = c.index_select(2, plg).permute(2, 0, 1); c = torch.rot90(c, int(rng.integers(0, 4)), (1, 2)); return c.flip(2) if rng.integers(0, 2) else c
model = teacher_model.HybridInk().cuda(); stems = nn.ModuleList([copy.deepcopy(model.depth_fusion) for _ in range(1 if a.shared else 4)]).cuda(); head = nn.Conv2d(32, 4, 1).cuda(); net = model.network
params = list(net.shared_encoder.parameters()) + list(net.shared_decoder.parameters()) + list(stems.parameters()) + list(head.parameters()); opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=.01, fused=True)
od = O / 'ckpt' / f'ssl{a.tag}_s{a.seed}'; od.mkdir(parents=True, exist_ok=True); t0 = time.time(); steps = 4 if a.smoke else a.steps; run = [0.0, 0.0, 0]
for step in range(1, steps + 1):
    lr = a.lr * min(1, step / (0.03 * steps)) * (.1 + .9 * (1 + np.cos(np.pi * step / steps)) / 2)
    for g in opt.param_groups: g['lr'] = lr
    sid = np.sort(rng.integers(0, 4, a.bs)); x = teacher_model.robust_mad(torch.stack([sample(int(s)) for s in sid]).float()[:, None])       # [B,1,17,384,384]
    tgt = x[:, 0, :16, 128:256, 128:256].reshape(a.bs, 4, 4, 128, 128).mean(2).clamp(-4, 4); xm = x.clone(); xm[..., 128:256, 128:256] = 0; s_ = torch.from_numpy(sid).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        f = stems[0](xm) if a.shared else torch.cat([stems[i](xm[s_ == i]) for i in range(4) if bool((s_ == i).any())]); out = head(net.shared_decoder(net.shared_encoder(f)))[..., 128:256, 128:256].float()
    loss = F.smooth_l1_loss(out, tgt); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step()
    run[0] += float(loss); run[1] += float(F.smooth_l1_loss(torch.zeros_like(tgt), tgt)); run[2] += 1
    if step % 25 == 0 or step == steps:
        with torch.no_grad(): cc = float(torch.corrcoef(torch.stack([out.flatten(), tgt.flatten()]))[0, 1])
        print(step, f'loss {run[0] / run[2]:.4f} (predicting nothing: {run[1] / run[2]:.4f}), correlation of prediction with the hidden tile {cc:+.3f}, {time.time() - t0:.0f}s', flush=True); run = [0.0, 0.0, 0]
body = {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith('network.')}; sd = lambda m: {('depth_fusion.' + k): v.detach().cpu() for k, v in m.state_dict().items()}
torch.save(dict(body=body, stems={s: sd(stems[0 if a.shared else i]) for i, s in enumerate(SCR)}, ctx_head=head.state_dict(), args=vars(a)), od / f'step{steps:05d}.pt'); print('saved', od, flush=True)
