import sys, time, torch, torch.nn as nn, torch.nn.functional as F, torchvision, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/HW/idea4"
def cb(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
class Cleaner(nn.Module):
    def __init__(self, load=True):
        super().__init__(); m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(512, 25)
        if load: m.load_state_dict(torch.load(f"{R}/outputs/greek_htr/runs/C_realbg/model.pt", map_location="cpu", weights_only=False)["model"])
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu); self.pool = m.maxpool; self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.d4 = cb(512 + 256, 128); self.d3 = cb(128 + 128, 96); self.d2 = cb(96 + 64, 64); self.d1 = cb(64 + 64, 32); self.d0 = cb(32 + 1, 16); self.out = nn.Conv2d(16, 1, 1)
    def enc_params(self): return [p for mod in (self.stem, self.l1, self.l2, self.l3, self.l4) for p in mod.parameters()]
    def dec_params(self): return [p for mod in (self.d4, self.d3, self.d2, self.d1, self.d0, self.out) for p in mod.parameters()]
    def forward(self, S):
        x = (S.repeat(1, 3, 1, 1) - 0.45) / 0.25
        s = self.stem(x); e1 = self.l1(self.pool(s)); e2 = self.l2(e1); e3 = self.l3(e2); e4 = self.l4(e3)
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        d = self.d4(up(e4, e3)); d = self.d3(up(d, e2)); d = self.d2(up(d, e1)); d = self.d1(up(d, s)); d = self.d0(up(d, S))
        return self.out(d)  # logits
def dice_loss(p, t): 
    i = (p * t).sum((1, 2, 3)); return (1 - (2 * i + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)).mean()
def bgnoise(pg, B, dev):
    out = []
    for _ in range(B):
        r = np.random.rand()
        if r < 0.5: out.append(pg.pool_crop(192)[None])
        else:
            n = pages.smooth_noise(1, 192, int(np.random.choice([8, 16, 32])), dev)[0] + 0.5 * torch.randn(1, 192, 192, device=dev) * np.random.rand()
            out.append(torch.sigmoid(n * 1.5))
    return torch.stack(out)
def batch(pg, B, dev, L=None):
    b = pg.sample(B, out=192, L=L if L is not None else pg.U(B, 0, 2.0), rot=180, mirror=True)
    P, C = b["P"], b["clean"]
    if L is None:
        m = torch.rand(B, device=dev) < 0.1; k = int(m.sum())
        if k: P = P.clone(); C = C.clone(); P[m] = bgnoise(pg, k, dev).to(P.dtype); C[m] = 0
    return pages.soft_rank(P), C
if __name__ == "__main__":
    steps, B = int(sys.argv[1]), int(sys.argv[2]); tag = sys.argv[3]; dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
    pg = pages.Pages(dev, "tr"); net = Cleaner().to(dev)
    opt = torch.optim.AdamW([dict(params=net.enc_params(), lr=1e-4), dict(params=net.dec_params(), lr=3e-4)], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 3e-4], total_steps=steps, pct_start=0.1)
    t0 = time.time(); log = []
    for it in range(steps):
        S, C = batch(pg, B, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = net(S)
        lo = lo.float(); p = torch.sigmoid(lo); loss = F.binary_cross_entropy_with_logits(lo, C) + dice_loss(p, C)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); log.append(loss.item())
        if it % 100 == 0 or it == steps - 1: print(it, f"{np.mean(log[-100:]):.4f}", f"{time.time()-t0:.0f}s", flush=True)
        if it % 1000 == 999: torch.save(net.state_dict(), f"{O}/cleaner_{tag}.pt")
    torch.save(net.state_dict(), f"{O}/cleaner_{tag}.pt"); np.save(f"{O}/loss_{tag}.npy", np.array(log)); print("time", time.time() - t0)
