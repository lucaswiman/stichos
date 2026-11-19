"""Idea 7b: the handwriting scorer trained on uninked weave (user suggestion, 2026-11-18). Same recipe as Idea 5 (frozen letter-classifier
backbones, linear heads, real windows + generated degradation ordering), plus weave taken straight from CT:
  weave images = band-passed CT brightness (four depth groups x three bands between 0.04 and 0.58 mm; code/scorer_loss/weave_copy.py),
  from the 48 frames of the three OTHER scrolls only (Scroll 1 stays a clean test), either polarity, rank-normalised like an ink map.
Two terms: (a) a weave image is 'no text'; (b) a text frame with weave mixed in scores below the clean frame and above the weave alone.
Text frames for (b): real Scroll 1 text windows and generated pages at low degradation. No ink model and no labels are involved in the weave.
usage: idea7_weave.py [steps=1000] [nheads=5]   -> heads outputs/scoring_eval/HW/idea5/idea7_weave_head{f}.pt"""
import sys, os, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import pages, bench, hw_model as H, weave_copy as WC
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; NH = int(sys.argv[2]) if len(sys.argv) > 2 else 5; R = pages.R; O = f"{R}/outputs/scoring_eval/HW/idea5"; tag = "idea7_weave"; dev = torch.device("cuda")
Sw, yw = bench.windows(); rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); ww = torch.tensor([r["weight"] for r in rows], device=dev); SW = torch.from_numpy(Sw).to(dev); YW = torch.from_numpy(yw).float().to(dev); TXT = torch.nonzero(YW > 0.5)[:, 0]
pg = pages.Pages(dev, "tr", realbg=False)
bank = f"{R}/data/greek_htr/weave_bank_o3.npy"
if not os.path.exists(bank):
    regs = np.load("/tmp/claude-1000/-home-lucaswiman-personal-scrollprize/a6958616-0678-4e14-9e73-9c0207e21910/scratchpad/regs.npy", mmap_mode="r"); wb = []
    for i in range(len(regs)):
        w = torch.from_numpy(WC.weave_images(np.asarray(regs[i]), sub=1)[:, 64:1088, 64:1088]); wb.append(F.interpolate(w[:, None], size=192, mode="area")[:, 0].numpy().astype(np.float16))
    np.save(bank, np.concatenate(wb)); print("weave bank built", np.concatenate(wb).shape, flush=True)
WB = torch.from_numpy(np.load(bank)).to(dev).float(); print(tag, "weave frames", tuple(WB.shape), flush=True)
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
def weave(B):   # B rank-normalised weave frames, random polarity
    j = torch.randint(0, len(WB), (B,), device=dev); sg = (torch.rand(B, 1, 1, device=dev) < 0.5).float() * 2 - 1; return pages.soft_rank((WB[j] * sg)[:, None])
nets = []; t0 = time.time()
for f, ck in enumerate(H.LETTER[:NH]):
    torch.manual_seed(f); np.random.seed(f); m = Net(ck).to(dev); m.train(); opt = torch.optim.AdamW(m.h.parameters(), lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(STEPS):
        i = torch.randint(0, len(SW), (32,), device=dev); lw = (F.binary_cross_entropy_with_logits(m(geo(SW[i][:, None])), YW[i], reduction="none") * ww[i]).mean()
        b = pg.sample(16, out=192, L=0.0, rot=180, mirror=True, realbg_p=0.0); L1 = torch.rand(16, device=dev) * 1.7; L2 = (L1 + 0.3 + torch.rand(16, device=dev) * 1.0).clamp(max=2.0)
        p1 = pages.soft_rank(pg.degrade(b["clean"], L1)); s1 = m(p1); s2 = m(pages.soft_rank(pg.degrade(b["clean"], L2))); sn = m(noise_fields(8))
        lr_ = F.softplus(-(s1 - s2)).mean() + F.softplus(-(torch.cat([s1, s2])[torch.randint(0, 32, (8,), device=dev)] - sn)).mean()
        # uninked weave: (a) weave alone is 'no text'; (b) text + weave below the clean text frame and above the weave alone
        wv = weave(16); base = torch.cat([SW[TXT[torch.randint(0, len(TXT), (8,), device=dev)]][:, None], p1[L1 < 0.9][:8]]); nb = len(base); gam = 0.4 + 0.6 * torch.rand(nb, 1, 1, 1, device=dev)
        g = geo(torch.cat([base, wv[:nb]], 1)); cl, w_ = g[:, :1], g[:, 1:]; bl = pages.soft_rank(cl + gam * w_); sc_, sb_, sw_ = m(cl), m(bl), m(w_)
        la = F.softplus(m(geo(wv))).mean(); lb = F.softplus(-(sc_ - sb_)).mean() + F.softplus(-(sb_ - sw_)).mean(); loss = lw + lr_ + la + lb; opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 250 == 0 or step == STEPS - 1: print(f"{tag} head {f} step {step} window {lw.item():.3f} ladder {lr_.item():.3f} weave-alone {la.item():.3f} mixed {lb.item():.3f} {time.time()-t0:.0f}s", flush=True)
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
sc = {g: score(bench.B(g)["S"]) for g in ("s1", "o3")}; np.savez(f"{O}/{tag}_scores.npz", **sc); print(tag, "window AUROC (in-sample)", round(bench.window_auroc(score(Sw)), 4), "| mean score of weave frames", round(float(score(weave(256)[:, 0].cpu().numpy()).mean()), 2))
bench.report(tag, sc, note="Idea 5 recipe + uninked weave from other-scroll CT: weave alone = no text; text + weave below clean text"); print(bench.HDR); bench.table([tag, "idea5_linear", "R192"])
