"""Letter-score gradients on geometry through a depth cost volume (2026-11-20). The argus maps at 41 depths (ds_argus.py) form a volume
A[depth, v, u]. A surface is a height field k(u, v) (control grid every 64 px, bilinear); its map is M(u, v) = A interpolated at depth
k(u, v), which is differentiable in k at the scale of the depth step (3 planes = 29 um), not of one voxel as in section 7. Objectives:
  letters : the letter score (arrangement contrast, LetterSeg fold A) of random 1 cm frames of M, differentiated through LetterSeg
  ink     : mean of M (more argus ink), the label-free baseline without the letter model
  smooth  : the regulariser only (control: cannot know the answer)
Start: the published surface plus an injected smooth error (max +-INJ planes), or the published surface itself ('drift' test). Coarse to
fine: A is blurred along depth with sigma 2, 1, 0 depth steps over thirds of the run. Volume 'up' = real; 'down' = wrong depth order (no
letters there: gains on it are manufactured). Truth: k = 0 and the w058 human labels (evaluation only).
usage: [DS_GRID=64] [DS_LAM=0.02] [DS_TAG=""] ds_grad.py [STEPS=300] [INJ=10] -> outputs/depthscan/grad<TAG>.md / .json"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F, cv2
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"; SC = f"{R}/data/pherc1447_scan"; O = f"{R}/outputs/depthscan"; STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300; INJ = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
for p in ("code/unread", "code/depthscan"): sys.path.insert(0, f"{R}/{p}")
import a1447_lib as LIB
PG = LIB.PG; off = json.load(open(f"{SC}/offsets.json")); kc = np.array(off["k_centre"]); K0, DK, ND = float(kc[0]), float(kc[1] - kc[0]), len(kc)
A = {d: torch.from_numpy(np.load(f"{SC}/maps_{d}.npy")).cuda() for d in ("up", "down")}; valid = np.load(f"{SC}/valid.npy"); h, w = valid.shape; vt = torch.from_numpy(valid).cuda()
D58 = f"{R}/data/pherc1447_ymn_w058"; lab = np.load(f"{D58}/lab96.npy")[:h, :w] > 0.5; msk = (np.load(f"{D58}/mask96.npy")[:h, :w] > 0) & valid; ms = np.zeros_like(msk); ms[::2, ::2] = msk[::2, ::2]; yl = lab[ms]
nets = {f: LIB.LSM.load(f) for f in ("foldA", "foldB")}
for n in nets.values():
    for p in n.parameters(): p.requires_grad_(False)
frames = [(y, x) for y in range(0, h - 1023, 384) for x in range(0, w - 1023, 384) if valid[y:y + 1024, x:x + 1024].mean() >= 0.9]
allpos = [(y, x) for y in range(0, h - 1023, 64) for x in range(0, w - 1023, 64) if valid[y:y + 1024, x:x + 1024].mean() >= 0.9]
GRID = int(os.environ.get("DS_GRID", 64)); LAM = float(os.environ.get("DS_LAM", 0.02)); TAGO = os.environ.get("DS_TAG", "")   # control grid spacing (px): 64 = dense (about 4000 heights), 1024 = one height per cm (about 30)
gh, gw = h // GRID + 2, w // GRID + 2
def full(G): return F.interpolate(G[None, None], size=((gh - 1) * GRID, (gw - 1) * GRID), mode="bilinear", align_corners=True)[0, 0, :h, :w]
def sample(vol, k, y, x, hh, ww, sig):   # map crop at heights k [hh, ww]; depth blur sigma in depth steps
    a = vol[:, y:y + hh, x:x + ww].float() / 255
    if sig > 0:
        r = int(3 * sig); g = torch.exp(-torch.arange(-r, r + 1, device="cuda").float() ** 2 / (2 * sig * sig)); g /= g.sum(); a = F.conv1d(F.pad(a.reshape(ND, 1, -1).permute(2, 1, 0), (r, r), mode="replicate"), g[None, None]).permute(2, 1, 0).reshape(ND, hh, ww)
    z = ((k - K0) / DK).clamp(0, ND - 1.001); i = z.floor().long(); f = z - i
    return (1 - f) * a.gather(0, i[None])[0] + f * a.gather(0, i[None] + 1)[0]
def pr(net, Q): return torch.sigmoid(net(PG.soft_rank(F.adaptive_avg_pool2d(Q[:, None], 192)).view(-1, 1, 192, 192))[2].float())[:, 0].flatten(1).topk(40).values.mean(1)
def contrast(net, Q, g): return pr(net, Q) - pr(net, torch.stack([LIB.shuf(q, g) for q in Q]))
@torch.no_grad()
def evaluate(vol, G):
    k = full(G); M = torch.cat([sample(vol, k[y:y + 512], y, 0, min(512, h - y), w, 0) for y in range(0, h, 512)]) * vt; Mn = M.cpu().numpy()
    ls = {f: float(np.mean([LIB.lscore(n, M[y:y + 1024, x:x + 1024]) for y, x in frames])) for f, n in nets.items()}; kn = k.cpu().numpy()
    return dict(lsA=ls["foldA"], lsB=ls["foldB"], auc=float(roc_auc_score(yl, Mn[ms])), ap=float(average_precision_score(yl, Mn[ms])), ink=float((Mn[valid] > 0.5).mean()), rms=float(np.sqrt((kn[valid] ** 2).mean())), rms_labelled=float(np.sqrt((kn[msk] ** 2).mean()))), kn
rng = np.random.default_rng(0); inj = cv2.GaussianBlur(rng.standard_normal((gh, gw)).astype(np.float32), (0, 0), max(0.7, 320 / GRID)); inj *= INJ / np.abs(inj).max(); inj_t = torch.from_numpy(inj).cuda()
def run(obj, volname, start, lam=LAM, lr=0.15, seed=0):
    vol = A[volname]; G = (inj_t.clone() if start == "injected" else torch.zeros(gh, gw, device="cuda")).requires_grad_(True); opt = torch.optim.Adam([G], lr=lr); g = torch.Generator(device="cuda"); g.manual_seed(seed); r2 = np.random.default_rng(seed)
    before, k0 = evaluate(vol, G.detach())
    for step in range(STEPS):
        sig = (2.0, 1.0, 0.0)[min(2, step * 3 // STEPS)]; k = full(G); lap = G[1:-1, 1:-1] * 4 - G[:-2, 1:-1] - G[2:, 1:-1] - G[1:-1, :-2] - G[1:-1, 2:]; loss = lam * (lap ** 2).mean()
        if obj != "smooth":
            Q = torch.stack([sample(vol, k[y:y + 1024, x:x + 1024], y, x, 1024, 1024, sig) for y, x in [allpos[i] for i in r2.integers(0, len(allpos), 6)]])
            loss = loss - (contrast(nets["foldA"], Q, g).mean() if obj == "letters" else Q.mean())
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): G.clamp_(K0, K0 + DK * (ND - 1))
    after, k1 = evaluate(vol, G.detach()); c = float(np.corrcoef((k1 - k0)[valid], -k0[valid])[0, 1]) if start == "injected" else None
    return dict(before=before, after=after, corr_correction=c)
res = {}; T = [f"Letter-score gradients on geometry through the depth volume (control grid every {GRID} px = {gh * gw} heights, {STEPS} steps, injected error max +-{INJ:.0f} planes of 9.6 um, RMS {float(np.sqrt((full(inj_t).cpu().numpy()[valid] ** 2).mean())):.1f}). Truth: height 0, w058 human labels.", "",
     "| Objective | volume | start | depth error RMS, planes (before -> after) | correction vs injected error (corr) | AUC vs labels | AP | letter score A (optimised) | letter score B (held out) | ink share |", "|---|---|---|---|---|---|---|---|---|---|"]
for obj, vn, st in (("letters", "up", "injected"), ("ink", "up", "injected"), ("smooth", "up", "injected"), ("letters", "up", "truth"), ("ink", "up", "truth"), ("letters", "down", "injected"), ("ink", "down", "injected"), ("letters", "down", "truth")):
    r = run(obj, vn, st); res[f"{obj}|{vn}|{st}"] = r; b, a = r["before"], r["after"]; f2 = lambda k_, d=3: f"{b[k_]:.{d}f} -> {a[k_]:.{d}f}"
    T.append(f"| {obj} | {'real' if vn == 'up' else 'wrong depth order (null)'} | {st} | {f2('rms', 2)} | {'' if r['corr_correction'] is None else format(r['corr_correction'], '+.2f')} | {f2('auc')} | {f2('ap')} | {b['lsA']:+.3f} -> {a['lsA']:+.3f} | {b['lsB']:+.3f} -> {a['lsB']:+.3f} | {f2('ink')} |"); print(T[-1], flush=True)
json.dump(res, open(f"{O}/grad{TAGO}.json", "w"), indent=1); open(f"{O}/grad{TAGO}.md", "w").write("\n".join(T) + "\n"); print(T[0])
