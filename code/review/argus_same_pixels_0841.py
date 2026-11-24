"""argus-v3 on the exact 48 PHerc0841 studio tiles (seed 99) and pixels used by the section 65-69 evaluations."""
import sys, os, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/foundation", "code/scorer_loss", "code/scoring_eval"): sys.path.insert(0, f"{R}/{p}")
os.environ["A2_CKPT"] = f"{R}/models/argus-v3/argus-v3.pth"
from wide_dense_adapt import load_supervised_studio_tiles
import a2_common as AC, teacher_model
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
items = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
print(len(items), "tiles;", sorted({it["dataset"] for it in items}))
model, _ = AC.load_model(train=False); T = 256
wv = np.hanning(T + 2)[1:-1]; HW = torch.from_numpy(np.outer(wv, wv).astype(np.float32)).cuda()
@torch.no_grad()
def run(c, tta):   # c: (16, 512, 512) uint8
    v = F.pad(torch.from_numpy(c).cuda()[None].float(), (T, T, T, T), mode="reflect")[0][AC.FWD]; n0 = v.shape[1]
    acc = torch.zeros(n0, n0, device="cuda"); ws = torch.zeros_like(acc)
    pos = [(y, x) for y in range(0, n0 - T + 1, 128) for x in range(0, n0 - T + 1, 128)]
    x = torch.stack([v[:, y:y + T, x_:x_ + T] for y, x_ in pos])
    out = torch.zeros(len(pos), T, T, device="cuda"); ops = [(k, f) for k in range(4) for f in (0, 1)] if tta else [(0, 0)]
    for k, f in ops:
        z = torch.rot90(x, k, (2, 3)); z = z.flip(3) if f else z
        with torch.autocast("cuda", dtype=torch.bfloat16): pr = model(teacher_model.robust_mad(z[:, None]))[:, 0].float().sigmoid()
        pr = pr.flip(2) if f else pr; out += torch.rot90(pr, -k, (1, 2)) / len(ops)
    for (y, x_), p in zip(pos, out): acc[y:y + T, x_:x_ + T] += p * HW; ws[y:y + T, x_:x_ + T] += HW
    return (acc / ws.clamp_min(1e-6))[T:T + 512, T:T + 512].cpu().numpy()
for tta in (False, True):
    for rev in (False, True):
        P, Y = [], []
        for it in items:
            c = it["ct"][::-1].copy() if rev else it["ct"]; pm = run(c, tta); m = it["mask"] > 0
            P.append(pm[m]); Y.append(it["mask"][m] == 2)
        P = np.concatenate(P); Y = np.concatenate(Y)
        print(f"argus tta={tta} reversed={rev}: AP {AP(Y, P):.3f} AUC {AUC(Y, P):.3f} prev {Y.mean():.3f} px {len(Y):,}", flush=True)
