"""Train L (3 x ResNet-18) or V (2 x ResNet-34). usage: d3_train.py --ens L|V --tag NAME [--judge judge.npz] [--mined mined.npz] [--init TAG] [--steps 3000] [--lr 1e-3] [--smoke]"""
import sys, json, time, argparse, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from d3_common import *
ap = argparse.ArgumentParser(); ap.add_argument("--ens", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--judge"); ap.add_argument("--mined"); ap.add_argument("--init")
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--sigma", type=float, default=None); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
if a.smoke: a.steps = 2
kind = a.ens; NM = 3 if kind == "L" else 2; arch = "resnet34" if kind == "V" else "resnet18"
Z = np.load(f"{D3}/d3_data.npz", allow_pickle=True); fold = Z["fold3" if kind == "L" else "fold2"]
PS = [Z["PS"]]; MS = torch.from_numpy(Z["MS"]).to(dev); AB = [Z["abs"]]; PR = [Z["pairs"]]; off = len(Z["PS"])
types = list(Z["types"]); SG = np.zeros((0, 5)); JP = np.zeros((0, 8)); mined_start = None
def shift(tab, cols, o): t = tab.copy(); t[:, cols] += o; return t
if a.mined:
    Q = np.load(a.mined); PS.append(Q["PS"]); AB.append(shift(Q["abs"], [0], off)); PR.append(shift(Q["pairs"], [0, 1], off)); off += len(Q["PS"])
    nab0 = len(Z["abs"]); npr0 = len(Z["pairs"])
if a.judge:
    Q = np.load(a.judge); PS.append(Q["PS"]); SG = shift(Q["single"], [0], off); JP = shift(Q["pairs"], [0, 1], off); off += len(Q["PS"])   # single: idx,rating,w,grp,msrc ; pairs as PR with ctype
PS = torch.from_numpy(np.concatenate(PS)).to(dev); AB = np.concatenate(AB); PR = np.concatenate(PR)
nab_base = len(Z["abs"]); npr_base = len(Z["pairs"]); is_mined_ab = np.arange(len(AB)) >= nab_base; is_mined_pr = np.arange(len(PR)) >= npr_base
def grp_ok(grp, k): return (grp < 0) | (fold[np.clip(grp.astype(int), 0, len(fold) - 1)] != k)
def sampler(grp, typ, k, mined=None, which="base"):
    ok = grp_ok(grp, k)
    if mined is not None: ok = ok & (mined if which == "mined" else ~mined)
    ii = np.flatnonzero(ok); t = typ[ii].astype(int); cnt = np.bincount(t); p = 1.0 / cnt[t]; return ii, p / p.sum()
def tens(x, dt=torch.float32): return torch.as_tensor(x, dtype=dt, device=dev)
ABt, PRt, SGt, JPt = tens(AB), tens(PR), tens(SG), tens(JP)
def batch_S(ens, idx, msrc, B_):
    P = PS[idx.long()].float(); M = torch.where((msrc >= 0)[:, None, None], MS[msrc.clamp(min=0).long()], torch.ones(1, dtype=torch.bool, device=dev)) if msrc is not None else None
    return ens.prep(P, M)
splits = []; t0 = time.time()
for k in range(NM):
    torch.manual_seed(k); rng = np.random.default_rng(k)
    net = make_net(arch).to(dev).to(memory_format=torch.channels_last)
    if a.init: net.load_state_dict(torch.load(f"{D3}/{a.init}_{k}.pt", map_location="cpu"))
    ens = Ens(kind, [net], sigma=a.sigma); net.train(); [p.requires_grad_(True) for p in net.parameters()]
    theta = torch.nn.Parameter(torch.tensor([-3., 0., 3.], device=dev)); ctint = torch.nn.Parameter(torch.zeros(16, device=dev))
    opt = torch.optim.AdamW(list(net.parameters()) + [theta, ctint], a.lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    ia, pa = sampler(AB[:, 3], AB[:, 4], k, is_mined_ab, "base"); ip, pp = sampler(PR[:, 4], PR[:, 5], k, is_mined_pr, "base")
    if a.mined: ima, pma = sampler(AB[:, 3], AB[:, 4], k, is_mined_ab, "mined"); imp, pmp = sampler(PR[:, 4], PR[:, 5], k, is_mined_pr, "mined")
    sg_ok = np.flatnonzero(grp_ok(SG[:, 3], k)) if len(SG) else []; jp_ok = np.flatnonzero(grp_ok(JP[:, 4], k)) if len(JP) else []
    splits.append([int(i) for i in range(len(Z["pid"])) if fold[Z["pid"][i]] == k])
    for step in range(a.steps):
        nab, npr = (24, 24) if a.mined else (32, 32)
        sa = ABt[rng.choice(ia, nab, p=pa)]; sp = PRt[rng.choice(ip, npr, p=pp)]
        if a.mined: sa = torch.cat([sa, ABt[rng.choice(ima, 8, p=pma)]]); sp = torch.cat([sp, PRt[rng.choice(imp, 8, p=pmp)]])
        nb = len(sa); np_ = len(sp)
        idx = torch.cat([sa[:, 0], sp[:, 0], sp[:, 1]]); msrc = torch.cat([sa[:, 5], sp[:, 6], sp[:, 6]])
        parts_sg = parts_jp = None
        if a.judge and len(SG):
            sgb = SGt[rng.choice(sg_ok, 16)]; idx = torch.cat([idx, sgb[:, 0]]); msrc = torch.cat([msrc, sgb[:, 4]]); ns_ = 16
            jpb = JPt[rng.choice(jp_ok, 16)]; idx = torch.cat([idx, jpb[:, 0], jpb[:, 1]]); msrc = torch.cat([msrc, jpb[:, 6], jpb[:, 6]]); nj = 16
        else: ns_ = nj = 0
        x = batch_S(ens, idx, msrc, None)
        # shared aug for pair members
        B = len(idx); a_ = rand_aff(B, smin=0.75, smax=1.25, shift=0.05); fl = (torch.rand(B, device=dev) < .5).float() * 2 - 1
        o = nb
        for (s0, n) in ((o, np_), ):
            pass
        # make pair partners share aug params
        def share(s0, n, s1):
            for kk in a_: a_[kk][s1:s1 + n] = a_[kk][s0:s0 + n]
            fl[s1:s1 + n] = fl[s0:s0 + n]
        share(nb, np_, nb + np_)
        if nj: share(nb + 2 * np_ + ns_, nj, nb + 2 * np_ + ns_ + nj)
        x = affine(x, flip=fl, **a_)
        with torch.autocast('cuda', dtype=torch.bfloat16): lo = net(x.contiguous(memory_format=torch.channels_last))[:, 0].float()
        la = lo[:nb]; loss = (F.binary_cross_entropy_with_logits(la, sa[:, 1], reduction="none") * sa[:, 2]).mean()
        lA, lB = lo[nb:nb + np_], lo[nb + np_:nb + 2 * np_]; loss = loss + (F.binary_cross_entropy_with_logits(lA - lB, sp[:, 2], reduction="none") * sp[:, 3]).mean()
        if ns_:
            ls = lo[nb + 2 * np_:nb + 2 * np_ + ns_]; r = sgb[:, 1]; lg = ls[:, None] - theta[None]; tgt = (r[:, None] > torch.arange(3, device=dev)[None]).float()
            loss = loss + F.binary_cross_entropy_with_logits(lg, tgt).mean() * 1.0
            j0 = nb + 2 * np_ + ns_; lJA, lJB = lo[j0:j0 + nj], lo[j0 + nj:j0 + 2 * nj]; ct = jpb[:, 7].long()
            lj = lJA - lJB + torch.where(ct >= 0, ctint[ct.clamp(min=0)], torch.zeros(1, device=dev))
            loss = loss + (F.binary_cross_entropy_with_logits(lj, jpb[:, 2], reduction="none") * jpb[:, 3]).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
        if step % 500 == 0 or step == a.steps - 1: print(f"member {k} step {step} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    net.eval(); torch.save(net.state_dict(), f"{D3}/{a.tag}_{k}.pt")
json.dump(splits, open(f"{D3}/split_{kind}.json", "w"))
print("done", a.tag, f"{time.time()-t0:.0f}s")
