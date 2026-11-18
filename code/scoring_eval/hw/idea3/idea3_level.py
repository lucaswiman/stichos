"""Idea 3: 'distance from clean Greek handwriting'. Train a network to predict how degraded a generated papyrus-page frame is
(level L in [0, 2]; pure background = 2.5); score of a real frame = minus the predicted level. No real ink maps or labels in training.
usage: idea3_level.py INIT(letter|rand) [steps=3000] [seed=0]"""
import sys, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages, bench
init = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
R = pages.R; O = f"{R}/outputs/scoring_eval/HW/idea3"; tag = f"idea3_{init}_s{seed}"; dev = torch.device("cuda"); torch.manual_seed(seed); np.random.seed(seed)
class Net(nn.Module):
    def __init__(self):
        super().__init__(); m = torchvision.models.resnet18(weights=None)
        if init == "letter":
            ck = torch.load(f"{R}/outputs/greek_htr/runs/C_realbg/model.pt", map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(ck["letters"])); m.load_state_dict(ck["model"])
        m.fc = nn.Linear(512, 1); self.m = m
    def forward(self, x): return self.m((x.repeat(1, 3, 1, 1) - 0.45) / 0.25)[:, 0]
m = Net().to(dev); lr = 1e-4 if init == "letter" else 1e-3; opt = torch.optim.AdamW(m.parameters(), lr); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=STEPS, pct_start=0.1)
pg = pages.Pages(dev, "tr"); pv = pages.Pages(dev, "va"); t0 = time.time()
def batch(p, B):
    L = torch.rand(B, device=dev) * 2.0; b = p.sample(B, out=192, L=L, rot=180, mirror=True); P = b["P"]; bgm = torch.rand(B, device=dev) < 0.1
    if bgm.any():
        P = P.clone(); P[bgm] = torch.stack([p.pool_crop(192) for _ in range(int(bgm.sum()))]).unsqueeze(1); L = torch.where(bgm, torch.full_like(L, 2.5), L)
    return pages.soft_rank(P), L
for step in range(STEPS):
    m.train(); S, L = batch(pg, 64)
    with torch.autocast("cuda", dtype=torch.bfloat16): pr = m(S).float()
    loss = F.smooth_l1_loss(pr, L); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if step % 500 == 0 or step == STEPS - 1:
        m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(123); np.random.seed(123); S, L = batch(pv, 256); pr = m(S).float(); torch.manual_seed(seed + step + 1); np.random.seed(seed + step + 1)
        print(f"{tag} step {step} loss {loss.item():.3f} val MAE {(pr-L).abs().mean().item():.3f} corr {np.corrcoef(pr.cpu().numpy(), L.cpu().numpy())[0,1]:.3f} {time.time()-t0:.0f}s", flush=True)
torch.save(m.state_dict(), f"{O}/{tag}.pt"); m.eval()
@torch.no_grad()
def score(S):
    sh = S.shape[:-2]; X = S.reshape(-1, 192, 192); out = np.zeros(len(X))
    for i in range(0, len(X), 256):
        x = torch.from_numpy(X[i:i + 256].astype(np.float32)).to(dev)[:, None]; l = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(4):
                for f in (False, True):
                    v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if f else v; l = l + m(v).float()
        out[i:i + 256] = (-l / 8).cpu().numpy()
    return out.reshape(sh)
W, y = bench.windows(); print(tag, "window AUROC", round(bench.window_auroc(score(W)), 4), flush=True)
sc = {g: score(bench.B(g)["S"]) for g in ("s1", "o3")}; np.savez(f"{O}/{tag}_scores.npz", **sc)
n1 = bench.names("s1"); n3 = bench.names("o3"); print(tag, "mean predicted level: Scroll 1 standard", -sc["s1"][n1.index("base128")].mean().round(2), "noisy input", -sc["s1"][n1.index("e3_noise40")].mean().round(2), "other scrolls public model", -sc["o3"][n3.index("base")].mean().round(2), "weak checkpoint", -sc["o3"][n3.index("l3_main_s80")].mean().round(2))
bench.report(tag, sc, note="predict degradation level of generated page frames; score = -level")
