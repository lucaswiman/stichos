"""Pooled label-free tracing over several Scroll 1 regions at once (2026-11-19). Every step draws frames from the LEFT halves of the six
traced regions (r1 r2 r7 r3 r4 r6), keeps only frames the starting map rates dense (top fraction --gate of ALL regions' frames by share of pixels > 0.5, one threshold), lets
LetterSeg trace the current map (fold that never used that region: foldA for r1 r2 r7, foldB for r3 r4 r6), keeps traced ink only where
the current map agrees (P >= --and), labels traced background (<= 0.1), and takes an ink-loss step. No Scroll 1 labels anywhere.
Right halves of the six regions and all of r5 r8 r9 stay untouched for scoring (round_eval.py).
--shuf T: trace the frame again with its 128 px blocks shuffled, map that tracing back, and keep ink labels only where it is < T
(strokes that also appear out of context are texture). --reflab: NOT label-free; uses <section>/ref.npy (a published prediction) as labels, to measure the ceiling of this adaptation.
usage: A2_CKPT=<full start ckpt> [A2_ALLW=1] pool_trace.py --tag NAME [--steps 300] [--nfr 2] [--lr 1e-3] [--gate 0.5] [--and 0.5] [--seed 0]
-> outputs/scorer_loss/pool/<NAME>/step<N>.pt (the adapted weights, as a2_adapt.py saves them)"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
from a2_common import *
import l3_train, dense_lib as DL, letterseg as LSM, pages as PG
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--steps", type=int, default=300); ap.add_argument("--nfr", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--gate", type=float, default=0.5); ap.add_argument("--and", dest="andt", type=float, default=0.5); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--regions", default="r1,r2,r7,r3,r4,r6"); ap.add_argument("--ck", default="100,200,300"); ap.add_argument("--fold", default="foldA"); ap.add_argument("--shuf", type=float, default=0.0); ap.add_argument("--full", action="store_true"); ap.add_argument("--reflab", action="store_true"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
if a.smoke: a.steps = 2
FOLD = dict(r1="foldA", r2="foldA", r7="foldA", r3="foldB", r4="foldB", r6="foldB"); REGS = a.regions.split(",")
od = f"{OUT}/pool/{a.tag}" + ("_smoke" if a.smoke else ""); os.makedirs(od, exist_ok=True)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
model, tp = load_model(train=True); print("trainable", sum(p.numel() for _, p in tp), "| start", os.environ.get("A2_CKPT", "weak model"), flush=True)
FOLD = {r: FOLD.get(r, a.fold) for r in REGS}   # regions of other scrolls (never seen by either fold) use --fold
nets = {t: LSM.load(t) for t in set(FOLD[r] for r in REGS)}
for n_ in nets.values(): [p_.requires_grad_(False) for p_ in n_.parameters()]
V, FR, CD, REFL = {}, {}, {}, {}
for r in REGS:
    ct = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy")[:, :(3072 if a.full else HALF)].copy(); v = to_vol(ct); P0 = torch.from_numpy(full_map(model, v)).cuda(); ne = torch.from_numpy(ct.max(-1) > 0).cuda()
    cand = [(y, x) for y in range(0, 3072 - 1023, 64) for x in range(0, ct.shape[1] - 1023, 64) if float(ne[y:y + 1024, x:x + 1024].float().mean()) >= 0.9]
    V[r] = v; CD[r] = (cand, np.array([float((P0[y:y + 1024, x:x + 1024] > 0.5).float().mean()) for y, x in cand]))
    if a.reflab: REFL[r] = torch.from_numpy(np.load(f"{DL.pilot(r)}/ref.npy").astype(np.float32)[:, :ct.shape[1]]).cuda()   # ceiling diagnostic: a published prediction as the labels
thr = np.quantile(np.concatenate([d for _, d in CD.values()]), 1 - a.gate) if a.gate < 1 else -1   # ONE threshold over all regions' frames
for r in REGS:
    cand, dens = CD[r]; FR[r] = [c for c, d in zip(cand, dens) if d >= thr]; print(f"{r}: {len(cand)} frames, {len(FR[r])} pass the global density gate (share > 0.5 >= {thr:.3f})", flush=True)
POOL = [(r, c) for r in REGS for c in FR[r]]; print('pooled frames', len(POOL), flush=True)   # frames drawn evenly from the pool, not region first
@torch.no_grad()
def trace(net, P):
    zi, _, _ = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0]
SG = torch.Generator(device="cuda"); SG.manual_seed(7 + a.seed)
def shuf(P, perm):   # 1024 px frame -> its 8x8 blocks of 128 px rearranged by perm
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); return B[perm].view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
def unshuf(Q, perm):   # put each block of a shuffled frame back where it came from
    B = Q.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); out = torch.empty_like(B); out[perm] = B; return out.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
opt = torch.optim.Adam([p for _, p in tp], lr=a.lr); log = []; t0 = time.time(); CK = ({int(c) for c in a.ck.split(',')} | {a.steps}) if not a.smoke else {2}
for step in range(1, a.steps + 1):
    lr = a.lr * min(1, step / 10); [g.__setitem__("lr", lr) for g in opt.param_groups]; opt.zero_grad(); tot = 0.0; st = []
    for _ in range(a.nfr):
        r, (fy, fx) = POOL[int(rng.integers(len(POOL)))]; ph = rng.integers(0, 128, 2); rot = int(rng.integers(0, 4)); flip = bool(rng.integers(0, 2))
        z = frame_logits(model, V[r], fy, fx, ph, rot, flip); P = z.sigmoid(); tr = trace(nets[FOLD[r]], P.detach())
        ink = (tr >= 0.6) & (P.detach() >= a.andt)
        if a.shuf > 0:   # stroke tracing + shuffling (user idea 2026-11-19): ink only where the stroke depends on the true arrangement of the tiles
            perm = torch.randperm(64, generator=SG, device="cuda"); trs = unshuf(trace(nets[FOLD[r]], shuf(P.detach(), perm)), perm); ink &= trs < a.shuf
        yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda"); yl[tr <= 0.1] = 1; yl[ink] = 2
        if a.reflab: rf = REFL[r][fy:fy + 1024, fx:fx + 1024]; yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda"); yl[rf < 0.2] = 1; yl[rf > 0.5] = 2
        loss = l3_train.loss_fn(z[None, None], yl[None]) / a.nfr; loss.backward(); tot += float(loss); st.append((r, float((yl == 2).float().mean()), float((yl == 1).float().mean())))
    gn = float(torch.nn.utils.clip_grad_norm_([p for _, p in tp], 1.0)); opt.step(); log.append(dict(step=step, loss=tot, gnorm=gn, frames=st))
    if step <= 3 or step % 20 == 0: print(f"{step} loss {tot:.3f} gnorm {gn:.3f} | " + ", ".join(f"{r_} ink {i_:.3f} bg {b_:.3f}" for r_, i_, b_ in st) + f" | {time.time() - t0:.0f}s", flush=True)
    if step in CK: torch.save({n_: p.detach().cpu() for n_, p in tp}, f"{od}/step{step:03d}.pt")
json.dump(dict(args=vars(a), log=log, secs=time.time() - t0), open(f"{od}/train.json", "w"))
