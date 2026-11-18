"""Idea 1: train the scorer directly on 'which of two maps of the same frame has higher label AP' (RankNet loss on score differences),
on one group of scrolls, and test on the other group (never the same frames). Start = letter classifier / H384lo / random.
usage: idea1_ranker.py TRAIN(s1|o3) INIT(letter|hwlo|rand|letter192|rand192) [steps=1500] [seed=0]
letter192 / rand192 = native 192 px input (the right scale for the letter classifier; the others upsample x2)."""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hw_model as H, bench
from bench_arms import score_S
g, init = sys.argv[1], sys.argv[2]; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1500; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
tag = f"idea1_{init}_train-{g}_s{seed}"; dev = torch.device("cuda"); torch.manual_seed(seed); rng = np.random.default_rng(seed)
b = bench.B(g); AP = b["AP"]; ok = np.where(np.isfinite(AP).all(0))[0]; S = torch.from_numpy(b["S"][:, ok].astype(np.float32)).to(dev); AP = AP[:, ok]
n, k = AP.shape; ii, jj, ff = np.where((AP[:, None, :] - AP[None, :, :]) >= 0.02)      # map ii beats map jj on frame ff
print(tag, "pairs", len(ii), "maps", n, "frames", k, flush=True)
arm = {"letter": "H384lo", "hwlo": "H384lo", "rand": "R384", "letter192": "H192lo", "rand192": "R192"}[init]; m = H.Net(arm, seed % 5).to(dev)
if init == "hwlo": m.load_state_dict(torch.load(f"{H.R}/outputs/scoring_eval/HW/H384lo/fold{seed % 5}.pt"))
lr = 1e-3 if init.startswith("rand") else 1e-4; opt = torch.optim.AdamW(m.parameters(), lr); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=STEPS, pct_start=0.1)
def aug2(x, y):
    B_ = x.shape[0]; th = torch.rand(B_, device=dev) * 2 * np.pi; sc = 0.8 + 0.2 * torch.rand(B_, device=dev); fl = (torch.rand(B_, device=dev) < 0.5).float() * 2 - 1
    c, s = torch.cos(th) * sc, torch.sin(th) * sc
    A = torch.stack([torch.stack([c * fl, -s, torch.zeros_like(c)], 1), torch.stack([s * fl, c, torch.zeros_like(c)], 1)], 1); G = F.affine_grid(A, x.shape, align_corners=False)
    return F.grid_sample(x, G, align_corners=False), F.grid_sample(y, G, align_corners=False)
t0 = time.time(); m.train()
for step in range(STEPS):
    q = rng.integers(0, len(ii), 32); xa, xb = aug2(S[ii[q], ff[q]][:, None], S[jj[q], ff[q]][:, None])
    sw = torch.rand(32, device=dev) < 0.5; x1 = torch.where(sw[:, None, None, None], xb, xa); x2 = torch.where(sw[:, None, None, None], xa, xb)
    with torch.autocast("cuda", dtype=torch.bfloat16): d = (m(x1)[:, 0] - m(x2)[:, 0]).float()
    loss = F.binary_cross_entropy_with_logits(d, (~sw).float()); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if step % 250 == 0 or step == STEPS - 1: print(f"{tag} step {step} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
os.makedirs(f"{H.R}/outputs/scoring_eval/HW/idea1", exist_ok=True); torch.save(m.state_dict(), f"{H.R}/outputs/scoring_eval/HW/idea1/{tag}.pt"); m.eval()
te = "o3" if g == "s1" else "s1"; sc = {te: score_S([m], bench.B(te)["S"])}; np.save(f"{H.R}/outputs/scoring_eval/HW/idea1/{tag}_{te}.npy", sc[te])
bench.report(tag, sc, note=f"trained on {g} pairs, tested on {te}")
