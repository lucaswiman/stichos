"""Idea 5: frozen handwriting model + a graded scale. The letter classifier's backbone stays frozen; only a small head on its pooled
features is trained, on two things at once:
  (a) the 678 human-labelled real windows (text / no text), as in the earlier frozen arm (H192fz), and
  (b) an ordering learned from generated papyrus-page frames: the same frame at a lower degradation level must score higher than at a
      higher level, and any page frame must score higher than a speckle/noise field.
(b) is meant to give the head a sense of 'closer to handwriting' among maps without letters, where H192fz was inverted.
No real other-scroll maps are used. Five heads on five letter checkpoints, 8 views. usage: idea5_fzladder.py HEAD(linear|mlp) [steps=1500] [w_rank=1.0] [backbone=letter|imagenet|random] [freeze=1|0]
Controls: backbone=imagenet (generic pretrained features, never saw letters), backbone=random (untrained features),
freeze=0 (backbone trained too; with backbone=random this is the current scorer's recipe plus the ordering loss), w_rank=0 (no ordering loss)."""
import sys, os, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages, bench, hw_model as H
head = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1500; WR = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; BB = sys.argv[4] if len(sys.argv) > 4 else "letter"; FRZ = (sys.argv[5] if len(sys.argv) > 5 else "1") == "1"
R = pages.R; O = f"{R}/outputs/scoring_eval/HW/idea5"; tag = f"idea5_{head}" + ("" if WR == 1.0 else f"_w{WR:g}") + ("" if BB == "letter" else f"_{BB}") + ("" if FRZ else "_ft"); dev = torch.device("cuda")
Sw, yw = bench.windows(); rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); ww = torch.tensor([r["weight"] for r in rows], device=dev); SW = torch.from_numpy(Sw).to(dev); YW = torch.from_numpy(yw).float().to(dev)
pg = pages.Pages(dev, "tr", realbg=False)
class Net(nn.Module):
    def __init__(self, ck):
        super().__init__(); m = torchvision.models.resnet18(weights=None)
        if BB == "letter": c = torch.load(H.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
        elif BB == "imagenet": m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"), map_location="cpu"))
        m.fc = nn.Identity(); self.m = m.eval(); [p.requires_grad_(not FRZ) for p in m.parameters()]
        self.h = nn.Linear(512, 1) if head == "linear" else nn.Sequential(nn.Linear(512, 128), nn.ReLU(True), nn.Linear(128, 1))
    def train(self, mode=True):
        super().train(mode)
        if FRZ: self.m.eval()
        return self
    def feat(self, x):
        with torch.set_grad_enabled(not FRZ and self.training), torch.autocast("cuda", dtype=torch.bfloat16): return self.m((x.repeat(1, 3, 1, 1) - 0.45) / 0.25).float()
    def forward(self, x): return self.h(self.feat(x))[:, 0]
def geo(x):
    B = x.shape[0]; th = torch.rand(B, device=dev) * 2 * math.pi; sc = 0.8 + 0.2 * torch.rand(B, device=dev); fl = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1; c, s = torch.cos(th) * sc, torch.sin(th) * sc
    A = torch.stack([torch.stack([c * fl, -s, torch.zeros_like(c)], 1), torch.stack([s * fl, c, torch.zeros_like(c)], 1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False, padding_mode="zeros")
def noise_fields(B):
    cell = int(np.random.choice([3, 5, 8, 16, 32])); n = pages.smooth_noise(B, 192, cell, dev) + torch.randn(B, 1, 192, 192, device=dev) * torch.rand(B, 1, 1, 1, device=dev); return pages.soft_rank(torch.sigmoid(n * 1.5))
nets = []; t0 = time.time()
for f, ck in enumerate(H.LETTER[:int(os.environ.get('NHEADS', 5))]):
    torch.manual_seed(f); np.random.seed(f); m = Net(ck).to(dev); m.train(); opt = torch.optim.AdamW([dict(params=m.h.parameters(), lr=1e-3)] + ([] if FRZ else [dict(params=m.m.parameters(), lr=1e-3 if BB == "random" else 1e-4)]), weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(STEPS):
        i = torch.randint(0, len(SW), (32,), device=dev); lw = (F.binary_cross_entropy_with_logits(m(geo(SW[i][:, None])), YW[i], reduction="none") * ww[i]).mean()
        b = pg.sample(16, out=192, L=0.0, rot=180, mirror=True, realbg_p=0.0); L1 = torch.rand(16, device=dev) * 1.7; L2 = (L1 + 0.3 + torch.rand(16, device=dev) * 1.0).clamp(max=2.0)
        s1 = m(pages.soft_rank(pg.degrade(b["clean"], L1))); s2 = m(pages.soft_rank(pg.degrade(b["clean"], L2))); sn = m(noise_fields(8))
        lr_ = F.softplus(-(s1 - s2)).mean() + F.softplus(-(torch.cat([s1, s2])[torch.randint(0, 32, (8,), device=dev)] - sn)).mean()
        loss = lw + WR * lr_; opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 500 == 0 or step == STEPS - 1: print(f"{tag} head {f} ({ck}) step {step} window loss {lw.item():.3f} ladder loss {lr_.item():.3f} {time.time()-t0:.0f}s", flush=True)
    nets.append(m.eval()); torch.save(m.h.state_dict() if FRZ else m.state_dict(), f"{O}/{tag}_head{f}.pt")
@torch.no_grad()
def score(S):
    sh = S.shape[:-2]; X = S.reshape(-1, 192, 192); out = np.zeros(len(X))
    for i in range(0, len(X), 256):
        x = torch.from_numpy(X[i:i + 256].astype(np.float32)).to(dev)[:, None]; l = 0
        for m in nets:
            for k in range(4):
                for fl in (False, True):
                    v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l = l + m(v)
        out[i:i + 256] = (l / (8 * len(nets))).cpu().numpy()
    return out.reshape(sh)
# held-out generated check: does the score fall with level, and where do noise fields sit?
pv = pages.Pages(dev, "va", realbg=False); torch.manual_seed(5); np.random.seed(5); b = pv.sample(128, out=192, L=0.0, realbg_p=0.0)
lv = {L: score(pages.soft_rank(pv.degrade(b["clean"], torch.full((128,), L, device=dev)))[:, 0].cpu().numpy()).mean() for L in (0.0, 0.5, 1.0, 1.5, 2.0)}
print(tag, "mean score by generated level", {k: round(float(v), 2) for k, v in lv.items()}, "noise fields", round(float(score(noise_fields(128)[:, 0].cpu().numpy()).mean()), 2), flush=True)
sc = {g: score(bench.B(g)["S"]) for g in ("s1", "o3")}; np.savez(f"{O}/{tag}_scores.npz", **sc); n1 = bench.names("s1"); n3 = bench.names("o3")
print(tag, "mean score: Scroll 1 standard", sc["s1"][n1.index("base128")].mean().round(2), "noisy input", sc["s1"][n1.index("e3_noise40")].mean().round(2), "other scrolls public", sc["o3"][n3.index("base")].mean().round(2), "half scale", sc["o3"][n3.index("k1_s0.5")].mean().round(2), "weak checkpoint", sc["o3"][n3.index("l3_main_s80")].mean().round(2), "final checkpoint", sc["o3"][n3.index("l3_main_s1200")].mean().round(2))
bench.report(tag, sc, note="frozen letter backbone; head trained on real windows + generated degradation ordering")
