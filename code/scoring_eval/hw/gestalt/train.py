"""usage: train.py backbone(letter|imagenet) [steps=1500]"""
import sys, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/gestalt")
import pages, hw_model as H
from gestalt import *
BB = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1500; tag = f"gestalt_{BB}"
z = np.load(f"{R}/outputs/hs_v2/limegs_frames.npz"); PC = torch.from_numpy(z["Pc"].astype(np.float32)).to(dev)[:, None]; MC = torch.from_numpy(z["Mc"].astype(np.float32)).to(dev)[:, None]; YW = torch.from_numpy(z["label"]).float().to(dev)
rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); ww = torch.tensor([r["weight"] for r in rows], device=dev)
assert len(rows) == len(YW) and ((np.array([r["label"] == "positive" for r in rows])) == z["label"]).all()
pg = pages.Pages(dev, "tr", realbg=False); NP = PC.shape[-1]
def real_batch(idx):
    B = len(idx); cov = 1.5 + 0.7 * torch.rand(B, device=dev); k = cov / 2.0   # Pc covers ~2 cm
    th = (torch.randint(0, 4, (B,), device=dev) * 90 + (torch.rand(B, device=dev) - 0.5) * 20) * math.pi / 180; fl = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    c, s = torch.cos(th) * k, torch.sin(th) * k; tx, ty = [(torch.rand(B, device=dev) - 0.5) * 0.1 for _ in range(2)]
    A = torch.stack([torch.stack([c * fl, -s, tx], 1), torch.stack([s * fl, c, ty], 1)], 1); g = F.affine_grid(A, (B, 1, NP, NP), align_corners=False)
    P = F.grid_sample(PC[idx], g, align_corners=False, padding_mode="zeros"); M = F.grid_sample(MC[idx], g, align_corners=False, padding_mode="zeros") > 0.99
    return F.interpolate(pages.soft_rank(P, M), size=192, mode="area")
def gen_rank(x): return F.avg_pool2d(pages.soft_rank(x), 2)
def noise_fields(B):
    cell = 2 * int(np.random.choice([3, 5, 8, 16, 32])); n = pages.smooth_noise(B, 384, cell, dev) + torch.randn(B, 1, 384, 384, device=dev) * torch.rand(B, 1, 1, 1, device=dev); return gen_rank(torch.sigmoid(n * 1.5))
t0 = time.time(); nets = []
for f, ck in enumerate(H.LETTER[:5]):
    torch.manual_seed(f); np.random.seed(f); bm = backbone(BB, ck); h = nn.Linear(512, 1).to(dev); opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(STEPS):
        i = torch.randint(0, len(PC), (32,), device=dev); lw = (F.binary_cross_entropy_with_logits(h(feat(bm, real_batch(i)))[:, 0], YW[i], reduction="none") * ww[i]).mean()
        b = pg.sample(16, out=384, L=0.0, rot=180, mirror=True, realbg_p=0.0); L1 = torch.rand(16, device=dev) * 1.7; L2 = (L1 + 0.3 + torch.rand(16, device=dev) * 1.0).clamp(max=2.0)
        s1 = h(feat(bm, gen_rank(pg.degrade(b["clean"], L1))))[:, 0]; s2 = h(feat(bm, gen_rank(pg.degrade(b["clean"], L2))))[:, 0]; sn = h(feat(bm, noise_fields(8)))[:, 0]
        lr_ = F.softplus(-(s1 - s2)).mean() + F.softplus(-(torch.cat([s1, s2])[torch.randint(0, 32, (8,), device=dev)] - sn)).mean()
        loss = lw + lr_; opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 250 == 0 or step == STEPS - 1: print(f"{tag} head {f} step {step} window {lw.item():.3f} ladder {lr_.item():.3f} {time.time()-t0:.0f}s", flush=True)
    torch.save(h.state_dict(), f"{O}/{tag}_head{f}.pt")
fn = gestalt_fn(tag); pv = pages.Pages(dev, "va", realbg=False); torch.manual_seed(5); np.random.seed(5); b = pv.sample(128, out=384, L=0.0, realbg_p=0.0)
lv = {L: fn(gen_rank(pv.degrade(b["clean"], torch.full((128,), L, device=dev)))[:, 0].cpu().numpy()).mean() for L in (0.0, 0.5, 1.0, 1.5, 2.0)}
print(tag, "held-out generated, mean score by level", {k: round(float(v), 2) for k, v in lv.items()}, "noise", round(float(fn(noise_fields(128)[:, 0].cpu().numpy()).mean()), 2))
