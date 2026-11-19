"""How much can ANY map-only model recover from the weak ink model's map? (2026-11-19)
A small U-Net is trained on real pairs (weak model's map -> standard model's map) from some Scroll 1 regions and tested on others.
Arms differ only in the starting weights: random, the letter classifier's encoder, or the handwriting cleaner (Idea 4 v2, trained on papyrus pages).
Reported on the test regions: AUROC for real vs not-real ink among the weak model's strokes (as confirm_bench.py), and the dense agreement
of the refined map with the standard map, next to the weak map's own agreement.
usage: confirm_ceiling.py ARM(random|letter|cleaner) TEST_REGIONS(comma) [steps=1500] [seed=0]"""
import sys, json, os, numpy as np, torch, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/scoring_eval/hw"); sys.path.insert(0, f"{R}/code/scoring_eval/hw/idea4")
import dense_lib as DL, pages
from cleaner import Cleaner, dice_loss
from sklearn.metrics import roc_auc_score
arm, test = sys.argv[1], sys.argv[2].split(","); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1500; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ALL = ["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9"]; train = [r for r in ALL if r not in test]; dev = "cuda"; torch.manual_seed(seed); rng = np.random.default_rng(seed)
D = {}
for r in ALL:
    ne = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ne[:, :, ::4]).max(-1) > 0
    D[r] = (torch.from_numpy(np.load(f"{S}/wtl/P0_{r}.npy").astype(np.float32)).to(dev), torch.from_numpy(DL.canon(r)).to(dev), torch.from_numpy(ne).to(dev))
pos = {r: [(y, x) for y in range(0, 2049, 64) for x in range(0, 2049, 64) if D[r][2][y:y + 1024:16, x:x + 1024:16].float().mean() > 0.98] for r in train}; train = [r for r in train if pos[r]]
net = Cleaner(load=(arm == "letter")).to(dev)
if arm == "cleaner": net.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/idea4/cleaner_v2.pt"))
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
def batch(B=32):
    X, Y = [], []
    for _ in range(B):
        r = train[rng.integers(len(train))]; y, x = pos[r][rng.integers(len(pos[r]))]; y = int(np.clip(y + rng.integers(-32, 33), 0, 2048)); x = int(np.clip(x + rng.integers(-32, 33), 0, 2048))
        p = D[r][0][y:y + 1024, x:x + 1024]; c = D[r][1][y:y + 1024, x:x + 1024]; k = int(rng.integers(4)); fl = bool(rng.integers(2))
        p = torch.rot90(p, k, (0, 1)); c = torch.rot90(c, k, (0, 1)); p = p.flip(1) if fl else p; c = c.flip(1) if fl else c; X.append(p); Y.append(c)
    X = pages.soft_rank(F.interpolate(torch.stack(X)[:, None], size=192, mode="area")).view(B, 1, 192, 192); Y = F.interpolate(torch.stack(Y)[:, None], size=192, mode="area")
    return X, Y
net.train()
for it in range(steps):
    X, Y = batch(); z = net(X); T = (Y > 0.5).float(); w = ((Y > 0.5) | (Y < 0.2)).float()
    loss = (F.binary_cross_entropy_with_logits(z, T, reduction="none") * w).sum() / w.sum() + dice_loss(torch.sigmoid(z) * w, T * w)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 250 == 0 or it == steps - 1: print(it, round(float(loss), 4), flush=True)
net.eval(); torch.save(net.state_dict(), f"{R}/outputs/scoring_eval/HW/idea4/cleaner_ceil_{arm}_{'-'.join(test)}_s{seed}.pt")   # same class and input as the Idea 4 cleaner: a2_adapt.py --cleaner ceil_...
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
    if r in train and r not in ("r3", "r6"): continue          # two training regions kept as an overfitting check
    P0, C, ne = [t.cpu().numpy() for t in D[r]]; V = refine(D[r][0]); ref = DL.Ref(r); st = (P0 > 0.5) & ne; yes = st & (C > 0.5); no = st & (C < 0.2); sel = yes | no
    au = float(roc_auc_score(yes[sel][::17], V[sel][::17])); a0 = ref(P0); a1 = ref(V); ab = ref(cv2.GaussianBlur(P0, (0, 0), 30))
    out[r] = dict(split="test" if r in test else "train", auroc=au, agree_weak=a0["all"], agree_weak_blurred=ab["all"], agree_refined=a1["all"], n_tiles=a1["n"])
    print(r, out[r], flush=True); np.save(f"{S}/confirm_ceiling/{arm}_{'-'.join(test)}_s{seed}_{r}.npy", V.astype(np.float16)) if r in test else None
json.dump(out, open(f"{S}/confirm_ceiling/{arm}_{'-'.join(test)}_s{seed}.json", "w"), indent=1)
