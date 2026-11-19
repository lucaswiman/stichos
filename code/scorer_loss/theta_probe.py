"""One-step probe: which objectives move the MAP toward the truth when their gradient goes into the ink model's 35,073 adapted weights? (2026-11-19)
For each objective: gradient w.r.t. the weights on a frame of the left half (averaged over N frames = one clean full-batch direction), then one
small step along minus that gradient, and the realised change of the map, dP, measured on frames of the RIGHT half (never used for the gradient):
  truth  = cosine between dP and the direction that raises the map's correlation with the standard model's map (random direction: about 0)
  weave  = largest |correlation| of dP with the band-passed CT of the frame (weave_copy.py), i.e. is the change a copy of the fibre weave
  size   = rms of dP per unit weight step (how much leverage the direction has on the map)
A 10-minute Adam run confounds the direction with optimiser drift; this isolates the direction. No Adam, no clipping, weights restored after each step.
Objectives:
  oracle   ink loss against the standard map (ink > 0.5, background < 0.2): the direction labels would give (upper reference)
  random   a random direction in weight space (lower reference)
  ctr      minus LetterSeg centre strength + 0.3 naming entropy, gradient THROUGH the letter model (the gradient route)
  ctrsm    the same averaged over 8 noisy copies of the letter model's input (noise sd 0.15): gradient of the smoothed response
  arr      arrangement contrast (centre strength as is minus with the ink model's tiles shuffled), gradient through the letter model
  trace    ink loss against LetterSeg's traced ink of the current map (>= 0.6 ink, <= 0.1 background): the tracing route, no gradient through LetterSeg
  pl       ink loss against the map's own confident pixels (plain pseudo-labels)
  anchor   ink loss on hand-labelled letters of the three other scrolls (nothing from Scroll 1)
usage: A2_REGION=rK theta_probe.py LETTERSEG_TAG [N=12]   -> outputs/scorer_loss/theta_probe_<region>.json"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R_ = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R_}/code/scorer_loss")
from a2_common import *
import l3_train, weave_copy as WC
sys.path.insert(0, f"{R_}/code/letters_truth"); sys.path.insert(0, f"{R_}/code/scoring_eval/hw")
import letterseg as LSM, pages as PG
tag = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 12; reg = REG or "r1"; torch.manual_seed(0); rng = np.random.default_rng(0)
ct, ink, sup, canon, pub = load_data(); v = to_vol(ct); model, tp = load_model(); train_p = [p for _, p in tp]; base = [p.detach().clone() for p in train_p]; LSN = LSM.load(tag); [p.requires_grad_(False) for p in LSN.parameters()]
canon_t = torch.from_numpy(canon).cuda(); WV = torch.from_numpy(WC.weave_images(ct, sub=4)).cuda(); nonempty = np.asarray(ct[::16, ::16]).max(-1) > 0
def pick(x_lo, x_hi, n):
    out = []
    while len(out) < n:
        fy = int(rng.integers(0, 2049)); fx = int(rng.integers(x_lo, x_hi + 1))
        if nonempty[fy // 16:(fy + 1024) // 16, fx // 16:(fx + 1024) // 16].mean() > 0.98 and float(canon_t[fy:fy + 1024, fx:fx + 1024].std()) > 0.05: out.append((fy, fx, rng.integers(0, 128, 2)))
    return out
TRAIN = pick(0, 512, N); TEST = pick(1536, 2048, 8)
def ls_out(P): zi, zc, zh = LSN(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return zi.float(), zc.float(), torch.sigmoid(zh.float())[0, 0]
def ctr_loss(zc, h): pc = F.softmax(zc, 1)[0]; ln_ = 1 - pc[24]; q = pc[:24] / ln_.clamp(min=1e-4); ent = (-(q * torch.log(q + 1e-6)).sum(0) * ln_.detach()).sum() / ln_.detach().sum().clamp(min=1e-4); return -h.flatten().topk(40).values.mean() + 0.3 * ent
def lab_loss(z, ink_m, bg_m): yl = torch.zeros(z.shape, dtype=torch.uint8, device="cuda"); yl[bg_m] = 1; yl[ink_m] = 2; return l3_train.loss_fn(z[None, None], yl[None])
# anchor data
C_ = f"{R_}/outputs/scoring_eval/L3/cache"; _lab = np.load(f"{C_}/lab.npy", mmap_mode="r"); _ctm = np.load(f"{C_}/ct.npy", mmap_mode="r"); _sh = np.array([float((np.asarray(_lab[i][::4, ::4]) > 0).mean()) for i in range(len(_lab))]); _ids = np.sort(np.random.default_rng(900).permutation(np.nonzero(_sh > 0.05)[0])[:120])
ACT = torch.from_numpy(np.stack([np.asarray(_ctm[i]) for i in _ids])).cuda(); ALAB = torch.from_numpy(np.stack([np.asarray(_lab[i]) for i in _ids])).cuda(); _lb = (ALAB > 0).cpu().numpy(); acand = np.array([(t, y, x) for t in range(len(_ids)) for y in range(0, 385, 64) for x in range(0, 385, 64) if _lb[t, y:y + 128, x:x + 128].sum() >= 600]); FWDt = torch.tensor(FWD, device="cuda")
def anchor_loss():
    sel = acand[rng.integers(0, len(acand), 32)]; xs = torch.stack([ACT[t, y:y + 128, x:x + 128].index_select(2, FWDt).permute(2, 0, 1) for t, y, x in sel]); ys = torch.stack([ALAB[t, y:y + 128, x:x + 128] for t, y, x in sel])
    with torch.autocast("cuda", dtype=torch.bfloat16): z_ = model(teacher_model.robust_mad(xs.float()[:, None]))
    return l3_train.loss_fn(z_, ys)
gvec = lambda l_: torch.cat([(g_ if g_ is not None else torch.zeros_like(p_)).flatten() for g_, p_ in zip(torch.autograd.grad(l_, train_p, retain_graph=True, allow_unused=True), train_p)]).float()
NAMES = ["oracle", "ctr", "ctrsm", "arr", "trace", "pl", "anchor"]; G = {k: [] for k in NAMES}; gen = torch.Generator(device="cuda"); gen.manual_seed(0)
for i, (fy, fx, ph) in enumerate(TRAIN):
    y0 = fy + 128 - int(ph[0]); x0 = fx + 128 - int(ph[1]); ZT = fwd(model, v[:, y0:y0 + 1152, x0:x0 + 1152], [(y_, x_) for y_ in range(0, 1152, 128) for x_ in range(0, 1152, 128)])
    asm = lambda zt: zt.view(9, 9, 128, 128).permute(0, 2, 1, 3).reshape(1152, 1152)[int(ph[0]):int(ph[0]) + 1024, int(ph[1]):int(ph[1]) + 1024]; z = asm(ZT); P = z.sigmoid(); T = canon_t[fy:fy + 1024, fx:fx + 1024]
    G["oracle"].append(gvec(lab_loss(z, T > 0.5, T < 0.2)))
    zi, zc, h = ls_out(P); G["ctr"].append(gvec(ctr_loss(zc, h)))
    S = PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192); sm = 0
    for _ in range(8): zi2, zc2, zh2 = LSN((S + 0.15 * torch.randn(S.shape, generator=gen, device="cuda")).clamp(0, 1)); sm = sm + ctr_loss(zc2.float(), torch.sigmoid(zh2.float())[0, 0]) / 8
    G["ctrsm"].append(gvec(sm))
    arr = torch.stack([ls_out(asm(ZT[torch.randperm(81, generator=gen, device="cuda")]).sigmoid())[2].flatten().topk(40).values.mean() for _ in range(2)]).mean() - h.flatten().topk(40).values.mean(); G["arr"].append(gvec(arr))
    tr = F.interpolate(torch.sigmoid(zi).detach(), size=1024, mode="bilinear", align_corners=False)[0, 0]; G["trace"].append(gvec(lab_loss(z, tr >= 0.6, tr <= 0.1)))
    q = torch.quantile(P.detach().flatten()[::7], torch.tensor([0.60, 0.88], device="cuda")); G["pl"].append(gvec(lab_loss(z, P.detach() >= q[1], P.detach() <= q[0])))
    G["anchor"].append(gvec(anchor_loss())); del ZT, z, P; print("frame", i, flush=True)
DIR = {k: torch.stack([g / (g.norm() + 1e-12) for g in gs]).mean(0) for k, gs in G.items()}; DIR["random"] = torch.randn(DIR["oracle"].shape, generator=gen, device="cuda") * torch.cat([p.detach().abs().flatten().clamp(min=1e-3) for p in train_p])
COS = {k: float(F.cosine_similarity(DIR[k], DIR["oracle"], 0)) for k in DIR}; AGREE = {k: float(torch.stack([F.cosine_similarity(a, b, 0) for i_, a in enumerate(G[k]) for b in G[k][i_ + 1:]]).mean()) for k in NAMES}
@torch.no_grad()
def maps(): return [frame_logits(model, v, fy, fx, ph).sigmoid() for fy, fx, ph in TEST]
def set_w(vec, eps):
    o = 0
    for p, b in zip(train_p, base): n = p.numel(); p.data.copy_(b if vec is None else b - eps * vec[o:o + n].view_as(p)); o += n
P0 = maps(); res = {}
def truth_dir(P, T): Pt = P.clone().requires_grad_(True); a = Pt - Pt.mean(); b = T - T.mean(); g, = torch.autograd.grad((a * b).sum() / (a.norm() * b.norm() + 1e-8), Pt); return g
TD = [truth_dir(P, canon_t[fy:fy + 1024, fx:fx + 1024]) for P, (fy, fx, ph) in zip(P0, TEST)]
def wcorr(d, fy, fx): x = F.avg_pool2d(d[None, None], 4)[0, 0]; x = (x - x.mean()) / (x.std() + 1e-8); W = WV[:, fy // 4:fy // 4 + 256, fx // 4:fx // 4 + 256]; W = (W - W.mean((1, 2), keepdim=True)) / (W.std((1, 2), keepdim=True) + 1e-8); return float((W * x[None]).mean((1, 2)).abs().max())
print(f"\n{reg}: one small step along each direction; change of the map on 8 frames of the untouched half\n{'direction':10s} {'toward truth':>12s} {'weave copy':>11s} {'map change per unit step':>25s} {'cosine with oracle direction (weights)':>40s} {'frame-to-frame agreement of its gradients':>42s}")
for k in ["oracle", "random"] + NAMES[1:]:
    d = DIR[k] / DIR[k].norm(); set_w(d, 0.05); P1 = maps(); set_w(None, 0); dP = [a - b for a, b in zip(P1, P0)]
    ct_ = float(np.mean([float((x * g).sum() / (x.norm() * g.norm() + 1e-12)) for x, g in zip(dP, TD)])); wv = float(np.mean([wcorr(x, fy, fx) for x, (fy, fx, ph) in zip(dP, TEST)])); sz = float(np.mean([float(x.pow(2).mean().sqrt()) for x in dP])) / 0.05
    res[k] = dict(truth=ct_, weave=wv, size=sz, cos_oracle=COS[k], agree=AGREE.get(k)); print(f"{k:10s} {ct_:+12.3f} {wv:11.3f} {sz:25.3f} {COS[k]:+40.3f} {AGREE.get(k, float('nan')):+42.3f}", flush=True)
json.dump(res, open(f"{OUT}/theta_probe_{reg}.json", "w"), indent=1)
