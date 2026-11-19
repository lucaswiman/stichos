"""Line search along label-free weight directions, with label-free judges choosing the step (2026-11-19).
theta_probe.py showed that the 35,073 adapted weights have a few dominant directions: in region 3 the label gradient is one consistent
direction (frame-to-frame cosine 0.94) and plain pseudo-labels point the exact opposite way (cosine -0.98). So instead of following a gradient
for 100 Adam steps, take directions that need no labels (pl = plain pseudo-labels, trace = LetterSeg's traced ink; each the mean of N per-frame
unit gradients from the left half), move the weights along them by a signed amount, and let label-free judges pick the amount:
  contrast = arrangement contrast (arrange_probe.py): LetterSeg centre strength of a frame minus that of the same frame with its 128 px tiles shuffled
  found    = letters LetterSeg finds per 1 cm frame (centre response > 0.5)
  srcAP    = label AP on hand-labelled tiles of the three other scrolls (known-good labels as judge)
Truth (not used by the judges): agreement with the standard map on the untouched right half. Judges are measured on the right half too.
usage: A2_REGION=rK line_probe.py LETTERSEG_TAG [N=16]  -> outputs/scorer_loss/line_probe_<region>.json"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R_ = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R_}/code/scorer_loss")
from a2_common import *
import l3_train, dense_lib as DL
from sklearn.metrics import average_precision_score
sys.path.insert(0, f"{R_}/code/letters_truth"); sys.path.insert(0, f"{R_}/code/scoring_eval/hw")
import letterseg as LSM, pages as PG
tag = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 16; reg = REG or "r1"; torch.manual_seed(0); rng = np.random.default_rng(0)
ct, ink, sup, canon, pub = load_data(); v = to_vol(ct); model, tp = load_model(); train_p = [p for _, p in tp]; base = [p.detach().clone() for p in train_p]; LSN = LSM.load(tag); [p.requires_grad_(False) for p in LSN.parameters()]; ref = DL.Ref(reg)
canon_t = torch.from_numpy(canon).cuda(); nonempty = np.asarray(ct[::16, ::16]).max(-1) > 0
def pick(x_lo, x_hi, n, need_text=False):
    out = []
    while len(out) < n:
        fy = int(rng.integers(0, 2049)); fx = int(rng.integers(x_lo, x_hi + 1))
        if nonempty[fy // 16:(fy + 1024) // 16, fx // 16:(fx + 1024) // 16].mean() > 0.98: out.append((fy, fx, rng.integers(0, 128, 2)))
    return out
TRAIN = pick(0, 512, N); JF = pick(1536, 2048, 24)
def lab_loss(z, ink_m, bg_m): yl = torch.zeros(z.shape, dtype=torch.uint8, device="cuda"); yl[bg_m] = 1; yl[ink_m] = 2; return l3_train.loss_fn(z[None, None], yl[None])
gvec = lambda l_: torch.cat([(g_ if g_ is not None else torch.zeros_like(p_)).flatten() for g_, p_ in zip(torch.autograd.grad(l_, train_p, retain_graph=True, allow_unused=True), train_p)]).float()
G = {k: [] for k in ("oracle", "trace", "pl")}
for i, (fy, fx, ph) in enumerate(TRAIN):
    z = frame_logits(model, v, fy, fx, ph); P = z.sigmoid(); T = canon_t[fy:fy + 1024, fx:fx + 1024]; G["oracle"].append(gvec(lab_loss(z, T > 0.5, T < 0.2)))
    with torch.no_grad(): tr = F.interpolate(torch.sigmoid(LSN(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192))[0].float()), size=1024, mode="bilinear", align_corners=False)[0, 0]
    G["trace"].append(gvec(lab_loss(z, tr >= 0.6, tr <= 0.1))); q = torch.quantile(P.detach().flatten()[::7], torch.tensor([0.60, 0.88], device="cuda")); G["pl"].append(gvec(lab_loss(z, P.detach() >= q[1], P.detach() <= q[0]))); del z, P
DIR = {k: torch.stack([g / (g.norm() + 1e-12) for g in gs]).mean(0) for k, gs in G.items()}; DIR = {k: d / d.norm() for k, d in DIR.items()}
print(reg, "cosines between directions: oracle.trace %+.3f, oracle.pl %+.3f, trace.pl %+.3f" % (float(DIR["oracle"] @ DIR["trace"]), float(DIR["oracle"] @ DIR["pl"]), float(DIR["trace"] @ DIR["pl"])), flush=True)
def set_w(vec, eps):
    o = 0
    for p, b in zip(train_p, base): n = p.numel(); p.data.copy_(b if vec is None else b - eps * vec[o:o + n].view_as(p)); o += n
# source tiles (not used anywhere else in this script)
C_ = f"{R_}/outputs/scoring_eval/L3/cache"; _lab = np.load(f"{C_}/lab.npy", mmap_mode="r"); _ctm = np.load(f"{C_}/ct.npy", mmap_mode="r"); _sh = np.array([float((np.asarray(_lab[i][::4, ::4]) > 0).mean()) for i in range(len(_lab))]); _ids = np.sort(np.random.default_rng(900).permutation(np.nonzero(_sh > 0.05)[0])[240:320])
SCT = [torch.from_numpy(np.array(_ctm[i])).cuda().permute(2, 0, 1)[FWD] for i in _ids]; SLB = [np.asarray(_lab[i]) for i in _ids]; p16 = [(y, x) for y in range(0, 512, 128) for x in range(0, 512, 128)]
gen = torch.Generator(device="cuda")
@torch.no_grad()
def judge():
    Pm = full_map(model, v).astype(np.float32); d = ref(Pm); Pt = torch.from_numpy(Pm).cuda(); gen.manual_seed(0); cs, ss, nf = [], [], []
    def h_of(P): return torch.sigmoid(LSN(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192))[2].float())[0, 0]
    for fy, fx, ph in JF:
        P = Pt[fy:fy + 1024, fx:fx + 1024]; h = h_of(P); cs.append(float(h.flatten().topk(40).values.mean())); nf.append(float((h > 0.5).sum()))
        for _ in range(2): B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); ss.append(float(h_of(B[torch.randperm(64, generator=gen, device="cuda")].view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)).flatten().topk(40).values.mean()))
    ps, ls = [], []
    for vv, l in zip(SCT, SLB): P = fwd(model, vv, p16, 96, False).view(4, 4, 128, 128).permute(0, 2, 1, 3).reshape(512, 512).sigmoid().cpu().numpy(); m = l[::2, ::2] > 0; ps.append(P[::2, ::2][m]); ls.append(l[::2, ::2][m] == 2)
    return dict(right=d["right"], left=d["left"], contrast=float(np.mean(cs) - np.mean(ss)), centre=float(np.mean(cs)), found=float(np.mean(nf)), srcAP=float(average_precision_score(np.concatenate(ls), np.concatenate(ps))))
res = {"start": judge()}; s0 = res["start"]; print(f"{reg} start: agreement right {s0['right']:.3f} | contrast {s0['contrast']:+.3f}, centre strength {s0['centre']:.3f}, letters found {s0['found']:.1f}, other scrolls' label AP {s0['srcAP']:.3f}", flush=True)
print(f"{'direction':8s} {'step':>6s} | {'agreement right':>15s} | {'contrast':>9s} {'centre':>7s} {'found':>6s} {'srcAP':>7s}")
for k in ("pl", "trace", "oracle"):
    for eps in (-1.6, -0.8, -0.4, -0.2, -0.1, 0.1, 0.2, 0.4, 0.8, 1.6):
        set_w(DIR[k], eps); r = judge(); set_w(None, 0); res[f"{k}:{eps}"] = r
        print(f"{k:8s} {eps:+6.2f} | {r['right'] - s0['right']:+15.3f} | {r['contrast'] - s0['contrast']:+9.3f} {r['centre'] - s0['centre']:+7.3f} {r['found'] - s0['found']:+6.1f} {r['srcAP'] - s0['srcAP']:+7.3f}", flush=True)
    json.dump(res, open(f"{OUT}/line_probe_{reg}.json", "w"), indent=1)
