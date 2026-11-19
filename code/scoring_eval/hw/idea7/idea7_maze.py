"""Idea 7: Idea 5 heads that have seen the maze. Same recipe as Idea 5 (frozen letter-classifier backbones, linear heads, real windows +
generated degradation ordering), plus one more ordering: a frame of a map that copies the CT weave must score below the same frame of the
starting map. The weave-copying maps are picked WITHOUT labels: checkpoints of the Scroll 1 adaptation runs whose weave-copy index
(code/scorer_loss/weave_copy.py; needs only the CT) is at least 0.20. usage: idea7_maze.py r1|r2|both [steps=1500]
r1 / r2 = maze examples from that region only, so the other region's checkpoints are a clean test (dense_holdout.py idea7_maze_r1 ...)."""
import sys, os, json, glob, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages, bench, hw_model as H
TR = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1500; R = pages.R; O = f"{R}/outputs/scoring_eval/HW/idea5"; S_ = f"{R}/outputs/scorer_loss"; tag = f"idea7_maze_{TR}"; dev = torch.device("cuda")
Sw, yw = bench.windows(); rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); ww = torch.tensor([r["weight"] for r in rows], device=dev); SW = torch.from_numpy(Sw).to(dev); YW = torch.from_numpy(yw).float().to(dev)
pg = pages.Pages(dev, "tr", realbg=False); FR = [(y, x) for y in range(0, 2049, 512) for x in range(0, 2049, 512)]
def frames(P): P = torch.from_numpy(P).to(dev); return pages.soft_rank(F.interpolate(torch.stack([P[y:y + 1024, x:x + 1024] for y, x in FR])[:, None], size=192, mode="area"))[:, 0]
MZ, ST = [], []
for A in {"r1": ["A2"], "r2": ["A2_r2"], "both": ["A2", "A2_r2"]}[TR]:
    s0 = frames(np.load(f"{S_}/{A}/none/map000.npy").astype(np.float32)); n = 0
    for wf in sorted(glob.glob(f"{S_}/{A}/*/weave.json")):
        r = os.path.basename(os.path.dirname(wf))
        if r.endswith("_avg"): continue
        for k, w in json.load(open(wf)).items():
            if w >= 0.20 and os.path.exists(f"{S_}/{A}/{r}/map{int(k):03d}.npy"): MZ.append(frames(np.load(f"{S_}/{A}/{r}/map{int(k):03d}.npy").astype(np.float32))); ST.append(s0); n += 1
    print(tag, A, "weave-copying checkpoints used:", n, flush=True)
MZ = torch.cat(MZ); ST = torch.cat(ST); print(tag, "maze frames", len(MZ), flush=True)
class Net(nn.Module):
    def __init__(self, ck):
        super().__init__(); m = torchvision.models.resnet18(weights=None); c = torch.load(H.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
        m.fc = nn.Identity(); self.m = m.eval(); [p.requires_grad_(False) for p in m.parameters()]; self.h = nn.Linear(512, 1)
    def train(self, mode=True): super().train(mode); self.m.eval(); return self
    def forward(self, x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): f = self.m((x.repeat(1, 3, 1, 1) - 0.45) / 0.25).float()
        return self.h(f)[:, 0]
def geo(x):
    B = x.shape[0]; th = torch.rand(B, device=dev) * 2 * math.pi; sc = 0.8 + 0.2 * torch.rand(B, device=dev); fl = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1; c, s = torch.cos(th) * sc, torch.sin(th) * sc
    A = torch.stack([torch.stack([c * fl, -s, torch.zeros_like(c)], 1), torch.stack([s * fl, c, torch.zeros_like(c)], 1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False, padding_mode="zeros")
def noise_fields(B):
    cell = int(np.random.choice([3, 5, 8, 16, 32])); n = pages.smooth_noise(B, 192, cell, dev) + torch.randn(B, 1, 192, 192, device=dev) * torch.rand(B, 1, 1, 1, device=dev); return pages.soft_rank(torch.sigmoid(n * 1.5))
nets = []; t0 = time.time()
for f, ck in enumerate(H.LETTER):
    torch.manual_seed(f); np.random.seed(f); m = Net(ck).to(dev); m.train(); opt = torch.optim.AdamW(m.h.parameters(), lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(STEPS):
        i = torch.randint(0, len(SW), (32,), device=dev); lw = (F.binary_cross_entropy_with_logits(m(geo(SW[i][:, None])), YW[i], reduction="none") * ww[i]).mean()
        b = pg.sample(16, out=192, L=0.0, rot=180, mirror=True, realbg_p=0.0); L1 = torch.rand(16, device=dev) * 1.7; L2 = (L1 + 0.3 + torch.rand(16, device=dev) * 1.0).clamp(max=2.0)
        s1 = m(pages.soft_rank(pg.degrade(b["clean"], L1))); s2 = m(pages.soft_rank(pg.degrade(b["clean"], L2))); sn = m(noise_fields(8))
        lr_ = F.softplus(-(s1 - s2)).mean() + F.softplus(-(torch.cat([s1, s2])[torch.randint(0, 32, (8,), device=dev)] - sn)).mean()
        j = torch.randint(0, len(MZ), (16,), device=dev); g = geo(torch.stack([ST[j], MZ[j]], 1)); lm = F.softplus(-(m(g[:, :1]) - m(g[:, 1:]))).mean()      # the same frame: starting map above weave-copying map
        loss = lw + lr_ + lm; opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 500 == 0 or step == STEPS - 1: print(f"{tag} head {f} step {step} window {lw.item():.3f} ladder {lr_.item():.3f} maze {lm.item():.3f} {time.time()-t0:.0f}s", flush=True)
    nets.append(m.eval()); torch.save(m.h.state_dict(), f"{O}/{tag}_head{f}.pt")
@torch.no_grad()
def score(S):
    sh = S.shape[:-2]; X = S.reshape(-1, 192, 192); out = np.zeros(len(X))
    for i in range(0, len(X), 256):
        x = torch.from_numpy(X[i:i + 256].astype(np.float32)).to(dev)[:, None]; l = 0
        for m in nets:
            for k in range(4):
                for fl in (False, True): v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l = l + m(v)
        out[i:i + 256] = (l / (8 * len(nets))).cpu().numpy()
    return out.reshape(sh)
sc = {g: score(bench.B(g)["S"]) for g in ("s1", "o3")}; np.savez(f"{O}/{tag}_scores.npz", **sc); print(tag, "window AUROC (in-sample)", round(bench.window_auroc(score(Sw)), 4))
bench.report(tag, sc, note="Idea 5 recipe + ordering: weave-copying maps (picked by the weave-copy index, no labels) below the starting map"); print(bench.HDR); bench.table([tag, "idea5_linear", "R192"])
