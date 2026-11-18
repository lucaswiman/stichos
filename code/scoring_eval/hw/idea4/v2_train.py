"""Idea 4 v2: handwriting cleaner trained on TWO sources of handwriting, with no real other-scroll maps used as negatives.
v1 failed because crops of real other-scroll ink maps were used as 'not handwriting': the cleaner learned that real ink-map
texture is background and deleted the clearest real letters.
Per batch (48): 20 HomerComp page frames (target = clean letter strokes); 20 real Scroll 1 windows labelled 'text' by a human
(target = the window's own strokes; input = a degraded copy); 4 real 'no text' windows and 4 synthetic noise fields (target 0).
The real windows come from 16 panels of the official Scroll 1 map; the benchmark's Scroll 1 segment is not among them.
usage: v2_train.py [steps=3000] [tag=v2]"""
import sys, json, time, math, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/idea4")
import pages, bench
from cleaner import Cleaner, dice_loss, O, R
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; tag = sys.argv[2] if len(sys.argv) > 2 else "v2"; dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
pg = pages.Pages(dev, "tr", realbg=False); Sw, yw = bench.windows(); rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); panel = np.array([r["panel_or_segment"] for r in rows])
vp = set(sorted(set(panel))[::5]); isva = np.array([p in vp for p in panel]); print("held-out panels", sorted(vp), "windows", int(isva.sum()), flush=True)
SW = torch.from_numpy(Sw).to(dev); POS = torch.from_numpy(np.where(yw & ~isva)[0]).to(dev); NEG = torch.from_numpy(np.where(~yw & ~isva)[0]).to(dev); VPOS = torch.from_numpy(np.where(yw & isva)[0]).to(dev)
def geo(x):
    B = x.shape[0]; th = torch.rand(B, device=dev) * 2 * math.pi; sc = 0.8 + 0.2 * torch.rand(B, device=dev); fl = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1; c, s = torch.cos(th) * sc, torch.sin(th) * sc
    A = torch.stack([torch.stack([c * fl, -s, torch.zeros_like(c)], 1), torch.stack([s * fl, c, torch.zeros_like(c)], 1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False, padding_mode="zeros")
def real_batch(idx, L):
    S = geo(SW[idx][:, None]); T = ((S - 0.25) / 0.5).clamp(0, 1); return pages.soft_rank(pg.degrade(S, L)), T
def noise_fields(B):
    n = pages.smooth_noise(B, 192, int(np.random.choice([8, 16, 32])), dev) + 0.5 * torch.randn(B, 1, 192, 192, device=dev) * torch.rand(B, 1, 1, 1, device=dev); return pages.soft_rank(torch.sigmoid(n * 1.5))
def batch():
    b = pg.sample(20, out=192, L=pg.U(20, 0, 2.0), rot=180, mirror=True, realbg_p=0.0); xs = [pages.soft_rank(b["P"])]; ts = [b["clean"]]
    x, t = real_batch(POS[torch.randint(0, len(POS), (20,), device=dev)], pg.U(20, 0, 2.0)); xs.append(x); ts.append(t)
    x, _ = real_batch(NEG[torch.randint(0, len(NEG), (4,), device=dev)], pg.U(4, 0, 0.6)); xs.append(x); ts.append(torch.zeros_like(x))
    xs.append(noise_fields(4)); ts.append(torch.zeros(4, 1, 192, 192, device=dev)); return torch.cat(xs), torch.cat(ts)
if __name__ == "__main__":
    net = Cleaner().to(dev); opt = torch.optim.AdamW([dict(params=net.enc_params(), lr=1e-4), dict(params=net.dec_params(), lr=3e-4)], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 3e-4], total_steps=steps, pct_start=0.1); t0 = time.time(); log = []
    for it in range(steps):
        net.train(); S, C = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = net(S)
        lo = lo.float(); loss = F.binary_cross_entropy_with_logits(lo, C) + dice_loss(torch.sigmoid(lo), C); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); log.append(loss.item())
        if it % 100 == 0 or it == steps - 1: print(it, f"{np.mean(log[-100:]):.4f}", f"{time.time()-t0:.0f}s", flush=True)
        if it % 500 == 499 or it == steps - 1: torch.save(net.state_dict(), f"{O}/cleaner_{tag}.pt")
    # held-out real text windows: does the cleaner restore degraded real handwriting?
    net.eval(); torch.manual_seed(1); np.random.seed(1); out = []
    dice = lambda p, t: ((2 * (p * t).sum((1, 2, 3)) + 1e-3) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1e-3)).mean().item()
    for L in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x, t = real_batch(VPOS[torch.arange(len(VPOS), device=dev) % len(VPOS)], torch.full((len(VPOS),), L, device=dev)); c = torch.sigmoid(net(x).float())
        out.append((L, dice(c, t), dice(x, t)))
    tb = "| level | Dice cleaned vs strokes | Dice input vs strokes |\n|---|---|---|\n" + "\n".join(f"| {L} | {a:.3f} | {b:.3f} |" for L, a, b in out); print("held-out real text windows\n" + tb)
    open(f"{O}/val_real_{tag}.md", "w").write(tb + "\n"); print("time", time.time() - t0)
