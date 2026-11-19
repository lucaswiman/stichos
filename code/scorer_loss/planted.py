"""Planted handwriting: a label-free handwriting prior matched to the weak model's own noise. (2026-11-19)
Clean handwriting from real papyrus pages (HomerComp, code/scoring_eval/hw/pages.py) is added, faintly, to crops of the weak ink model's map,
and a U-Net (same class and input as the Idea 4 cleaner) learns to recover the planted handwriting. No ink labels and no standard map are used
in training; the only Scroll 1 input is the weak model's own map. True ink raises the weak map by about 0.15-0.25 on a noise of std 0.14
(measured on five regions), so the planted amplitude is drawn from 0.10-0.28.
Noise crops come from regions other than the test regions ('others', cross-fitted: the refiner never sees the map it is applied to), from the
test regions themselves ('self'), or from all nine ('all').
Reported on the test regions as in confirm_ceiling.py: AUROC for real vs not-real ink among the weak model's strokes, and dense agreement.
usage: planted.py INIT(random|letter|cleaner) TEST_REGIONS(comma) NOISE(others|self|all) [steps=1500] [seed=0] [amp_lo=0.10] [amp_hi=0.28]
Options added after the first runs failed (real ink inside the borrowed noise was being labelled "not ink"), set by environment variables:
  PL_MODEL=mult  planted ink raises the map the way real ink does: map * (1 + g * strokes) + a * strokes, g 0.10-0.45, a 0-0.12
                 (measured: real ink multiplies the weak map's texture by about 1.2 and adds about 0.06), instead of adding clean strokes
  PL_MODEL=depth planted ink follows the measured profile: +0.05 at a stroke's edge plus 0.03 per px of depth inside the stroke, times 0.4-1.2
                 (the weak model answers the core of thick strokes strongly and their edges hardly at all)
  PL_SCR=1       the noise crop is cut into 1.2 mm tiles and shuffled, so real letters in it are broken up but the texture is kept
  PL_PU=0.12     non-negative PU loss: the noise is treated as unlabelled, with that share of it assumed to be real ink
  PL_IGN=1       diagnostic only (uses the standard map): real ink in the noise is left out of the loss"""
import sys, json, os, numpy as np, torch, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/scoring_eval/hw"); sys.path.insert(0, f"{R}/code/scoring_eval/hw/idea4")
import dense_lib as DL, pages
from cleaner import Cleaner, dice_loss
from sklearn.metrics import roc_auc_score
arm, test, noise = sys.argv[1], sys.argv[2].split(","), sys.argv[3]; steps = int(sys.argv[4]) if len(sys.argv) > 4 else 1500; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
alo = float(sys.argv[6]) if len(sys.argv) > 6 else 0.10; ahi = float(sys.argv[7]) if len(sys.argv) > 7 else 0.28
ALL = ["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9"]; bank = noise.split(",") if noise.startswith("r") else {"others": [r for r in ALL if r not in test], "self": test, "all": ALL}[noise]; dev = "cuda"; torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
MODEL = os.environ.get("PL_MODEL", "add"); SCR = os.environ.get("PL_SCR", "0") == "1"; PU = float(os.environ.get("PL_PU", "0")); IGN = os.environ.get("PL_IGN", "0") == "1"
IGNF = os.environ.get("PL_IGNFILE", ""); IGNT = float(os.environ.get("PL_IGNTHR", "0.3")); XT = os.environ.get("PL_TAG", "")   # PL_IGNFILE: maps (path with {reg}) from another planted model; places it calls ink are left out of the loss
tag = f"planted_{arm}_{'-'.join(test)}_{noise}_s{seed}" + ("" if (alo, ahi) == (0.10, 0.28) else f"_a{alo}-{ahi}") + ("" if MODEL == "add" else "_" + MODEL) + ("_scr" if SCR else "") + (f"_pu{PU}" if PU else "") + ("_ign" if IGN else "") + ("_ignpred" if IGNF else "") + XT; os.makedirs(f"{S}/planted", exist_ok=True)
D = {}
for r in ALL:
    ne = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ne[:, :, ::4]).max(-1) > 0
    D[r] = (torch.from_numpy(np.load(f"{S}/wtl/P0_{r}.npy").astype(np.float32)).to(dev), torch.from_numpy(ne).to(dev), torch.from_numpy(DL.canon(r)).to(dev))
    if IGNF and r in bank: D[r] = D[r] + (torch.from_numpy(np.load(IGNF.format(reg=r)).astype(np.float32)).to(dev),)
pos = {r: [(y, x) for y in range(0, 2049, 64) for x in range(0, 2049, 64) if D[r][1][y:y + 1024:16, x:x + 1024:16].float().mean() > 0.98] for r in bank}; bank = [r for r in bank if pos[r]]
pg = pages.Pages(dev, "tr", realbg=False)
net = Cleaner(load=(arm == "letter")).to(dev)
if arm == "cleaner": net.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/idea4/cleaner_v2.pt"))
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
def dih(t, k, fl): t = torch.rot90(t, k, (-2, -1)); return t.flip(-1) if fl else t
def scramble(t, perm): return t.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128)[perm].view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
def batch(B=32):
    N, RI = [], []
    for _ in range(B):
        r = bank[rng.integers(len(bank))]; y, x = pos[r][rng.integers(len(pos[r]))]; y = int(np.clip(y + rng.integers(-32, 33), 0, 2048)); x = int(np.clip(x + rng.integers(-32, 33), 0, 2048))
        n_ = D[r][0][y:y + 1024, x:x + 1024]; c_ = D[r][3 if IGNF else 2][y:y + 1024, x:x + 1024]
        if SCR: perm = torch.randperm(64, device=dev); n_ = scramble(n_, perm); c_ = scramble(c_, perm)
        k, fl = int(rng.integers(4)), bool(rng.integers(2)); N.append(dih(n_, k, fl)); RI.append(dih(c_, k, fl))
    N = F.interpolate(torch.stack(N)[:, None], size=192, mode="area"); RI = F.max_pool2d(F.interpolate(torch.stack(RI)[:, None], size=192, mode="area"), 7, 1, 3) > (IGNT if IGNF else 0.3)     # real ink in the noise (PL_IGN), or ink suspected by another model (PL_IGNFILE)
    Cc = pg.sample(B, out=192, L=0.0, rot=8.0, mirror=True, realbg_p=0.0)["clean"]; Cc = torch.stack([dih(Cc[i], int(rng.integers(4)), bool(rng.integers(2))) for i in range(B)])
    Cc = Cc * (torch.rand(B, 1, 1, 1, device=dev) > 0.15).float()                      # some frames get nothing planted
    Sg = pages.blur(Cc, torch.rand(B, device=dev) * 1.0 + 0.5)
    if MODEL == "depth":   # measured on four regions: the weak map rises by about 0.05 at a stroke's edge plus 0.03 per px of depth inside it (to about +0.25 at the core of a thick stroke; half that in region 7)
        inkm = (Cc > 0.5).float(); cur = inkm; dep = torch.zeros_like(inkm)
        for _ in range(8): cur = -F.max_pool2d(-cur, 3, 1, 1); dep = dep + cur
        Pm = N + (torch.rand(B, 1, 1, 1, device=dev) * 0.8 + 0.4) * pages.blur(0.05 * inkm + 0.03 * dep, 0.7)
    elif MODEL == "mult": g = torch.rand(B, 1, 1, 1, device=dev) * 0.35 + 0.10; a = torch.rand(B, 1, 1, 1, device=dev) * 0.12; Pm = N * (1 + g * Sg) + a * Sg
    else: a = torch.rand(B, 1, 1, 1, device=dev) * (ahi - alo) + alo; Pm = N + a * Sg
    X = pages.soft_rank(Pm).view(B, 1, 192, 192); return X, Cc, RI
bce = lambda z, t: F.binary_cross_entropy_with_logits(z, torch.full_like(z, t))
@torch.no_grad()
def quick(r):   # stroke AUROC on a test region, one view, 25 frames
    P0 = D[r][0]; V = torch.zeros_like(P0); n = torch.zeros_like(P0)
    for y in range(0, 2049, 512):
        for x in range(0, 2049, 512): V[y:y + 1024, x:x + 1024] += F.interpolate(torch.sigmoid(net(pages.soft_rank(F.interpolate(P0[y:y + 1024, x:x + 1024][None, None], size=192, mode="area")).view(1, 1, 192, 192))), size=1024, mode="bilinear", align_corners=False)[0, 0]; n[y:y + 1024, x:x + 1024] += 1
    st = (P0 > 0.5) & D[r][1]; C = D[r][2]; sel = st & ((C > 0.5) | (C < 0.2)); return float(roc_auc_score((C[sel] > 0.5).cpu().numpy()[::17], (V / n)[sel].cpu().numpy()[::17]))
for it in range(steps):
    net.train(); X, Y, RI = batch(); z = net(X); T = (Y > 0.5).float(); w = ((Y > 0.5) | (Y < 0.2)).float()
    if IGN or IGNF: w = w * (1 - (RI & (Y < 0.2)).float())
    if PU > 0:
        pos_ = T > 0.5; unl = (Y < 0.2); loss = PU * bce(z[pos_], 1.0) + torch.relu(bce(z[unl], 0.0) - PU * bce(z[pos_], 0.0)) if pos_.any() else bce(z[unl], 0.0)
    else: loss = (F.binary_cross_entropy_with_logits(z, T, reduction="none") * w).sum() / w.sum() + dice_loss(torch.sigmoid(z) * w, T * w)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 300 == 0 or it == steps - 1: net.eval(); print(it, round(float(loss.detach()), 4), "stroke AUROC on test regions:", {r: round(quick(r), 3) for r in test}, flush=True)
net.eval(); torch.save(net.state_dict(), f"{R}/outputs/scoring_eval/HW/idea4/cleaner_{tag}.pt")
@torch.no_grad()
def refine(P):
    acc = torch.zeros_like(P); n = torch.zeros_like(P)
    for y in range(0, 2049, 256):
        for x in range(0, 2049, 256):
            Sx = pages.soft_rank(F.interpolate(P[y:y + 1024, x:x + 1024][None, None], size=192, mode="area")).view(1, 1, 192, 192); a = 0
            for k in range(4):
                for fl in (False, True):
                    v = torch.rot90(Sx, k, (2, 3)); v = v.flip(3) if fl else v; c = torch.sigmoid(net(v)); c = c.flip(3) if fl else c; a = a + torch.rot90(c, -k, (2, 3))
            acc[y:y + 1024, x:x + 1024] += F.interpolate(a / 8, size=1024, mode="bilinear", align_corners=False)[0, 0]; n[y:y + 1024, x:x + 1024] += 1
    return (acc / n).cpu().numpy()
out = {}
for r in ALL:
    if r not in test and (r not in ("r3", "r6") or noise.startswith("r")): continue
    P0 = D[r][0].cpu().numpy(); ne = D[r][1].cpu().numpy(); C = D[r][2].cpu().numpy(); V = refine(D[r][0]); ref = DL.Ref(r); st = (P0 > 0.5) & ne; yes = st & (C > 0.5); no = st & (C < 0.2); sel = yes | no
    au = float(roc_auc_score(yes[sel][::17], V[sel][::17])); a0 = ref(P0); a1 = ref(V); ab = ref(cv2.GaussianBlur(P0, (0, 0), 30))
    out[r] = dict(split="test" if r in test else "noise bank" if r in bank else "other", auroc=au, agree_weak=a0["all"], agree_weak_blurred=ab["all"], agree_refined=a1["all"], n_tiles=a1["n"])
    print(r, out[r], flush=True)
    if r in test: np.save(f"{S}/planted/{tag}_{r}.npy", V.astype(np.float16))
json.dump(out, open(f"{S}/planted/{tag}.json", "w"), indent=1)
