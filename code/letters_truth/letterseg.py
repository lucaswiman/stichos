"""LetterSeg: a whole-frame handwriting model that outputs the ink pixels AND the letters. (2026-11-19)
Input: a frame of an ink map at the scorer's working scale (1 cm = 192 px, soft-rank normalised), any position, no letter boxes needed.
Outputs: ink [B,1,H,W] logits (the handwriting strokes), cls [B,25,H/4,W/4] logits (which letter each place belongs to; 24 = none),
ctr [B,1,H/4,W/4] logits (letter centres). A letter = a centre peak + its class + the ink pixels around it.
Training data (no ink labels, no standard map): real papyrus handwriting pages (HomerComp, pages.py, letter boxes and classes known) added at
a random strength to crops of the weak ink model's own map of Scroll 1 regions outside the test fold. Strength 0.08-1.5 (log-uniform): about
0.15 is how true ink shows in the weak map, above 0.6 the strokes dominate as in a good map; half the samples use imperfect strokes
(pages.degrade). Pages are upright and unmirrored; other orientations are handled by running the model on turned / mirrored views.
usage: letterseg.py train TAG NOISE_REGIONS(comma) [steps=6000] [seed=0]
LS_GEN=v2 (after the first planted runs): half the samples are in the weak-map regime with ink planted by the measured profile (+0.05 at a
stroke's edge plus 0.03 per px of depth inside it, times 0.4-1.2), half in the good-map regime (strength 0.3-1.5).
LS_IGNFILE=path with {reg}: maps from a planted model trained on other noise; where they suspect ink in the noise crop (>= LS_IGNTHR, default
0.3) and nothing is planted, the losses are switched off (the noise may hold real, unlabelled ink there)."""
import sys, os, json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"; O = f"{R}/outputs/letterseg"
sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/scoring_eval/hw"); sys.path.insert(0, f"{R}/code/scoring_eval/hw/idea4")
import pages
from cleaner import Cleaner, cb, dice_loss
LET = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"); dev = "cuda"; GENV = os.environ.get("LS_GEN", "v1"); IGNF = os.environ.get("LS_IGNFILE", ""); IGNT = float(os.environ.get("LS_IGNTHR", "0.3"))
class LetterSeg(Cleaner):
    def __init__(s, load=True):
        super().__init__(load=load); s.cls = nn.Sequential(cb(64, 96), nn.Conv2d(96, 25, 1)); s.ctr = nn.Sequential(cb(64, 32), nn.Conv2d(32, 1, 1))
    def forward(s, Sx):
        x = (Sx.repeat(1, 3, 1, 1) - 0.45) / 0.25; st = s.stem(x); e1 = s.l1(s.pool(st)); e2 = s.l2(e1); e3 = s.l3(e2); e4 = s.l4(e3)
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        d = s.d4(up(e4, e3)); d = s.d3(up(d, e2)); d2 = s.d2(up(d, e1)); d = s.d1(up(d2, st)); d = s.d0(up(d, Sx)); s.last_d2 = d2; return s.out(d), s.cls(d2), s.ctr(d2)   # last_d2 [B,64,H/4,W/4]: features the letter and centre outputs are read from
def load(tag): m = LetterSeg(load=False).to(dev); m.load_state_dict(torch.load(f"{O}/{tag}.pt", map_location=dev)); return m.eval()
def targets(clean, let, q=4):
    """clean [B,1,H,W], let [B,L,5] (cx, cy, w, h, class; class -1 = not usable). -> ink target, class map [B,H/q,W/q] (24 none, 255 ignore), centre heat [B,1,H/q,W/q]."""
    B, _, H, W = clean.shape; h, w = H // q, W // q; ys = (torch.arange(h, device=clean.device) + 0.5) * q; xs = (torch.arange(w, device=clean.device) + 0.5) * q
    dx = (xs[None, None] - let[..., 0:1]) / (let[..., 2:3] * 0.5 + 1e-3); dy = (ys[None, None] - let[..., 1:2]) / (let[..., 3:4] * 0.5 + 1e-3)      # [B,L,w], [B,L,h] in half-box units
    d = torch.maximum(dy.abs()[:, :, :, None], dx.abs()[:, :, None, :]); real = (let[..., 2] > 1) & (let[..., 0] > -W) & (let[..., 0] < 2 * W)       # [B,L,h,w]
    d = torch.where(real[:, :, None, None], d, torch.full_like(d, 9.0)); dm, j = d.min(1); cls = let[..., 4].long().gather(1, j.view(B, -1)).view(B, h, w)
    ink = F.avg_pool2d(clean, q)[:, 0] > 0.25; cm = torch.full((B, h, w), 24, dtype=torch.long, device=clean.device); inbox = dm <= 1.0
    cm[ink & inbox & (cls >= 0)] = cls[ink & inbox & (cls >= 0)]; cm[ink & (~inbox | (cls < 0))] = 255                                             # strokes of letters whose class is unknown: ignored
    ok = (let[..., 4] >= 0) & (let[..., 0] >= 0) & (let[..., 0] < W) & (let[..., 1] >= 0) & (let[..., 1] < H)
    g = torch.exp(-((ys[None, None, :, None] - let[..., 1, None, None]) ** 2 + (xs[None, None, None, :] - let[..., 0, None, None]) ** 2) / (2 * (2.0 * q) ** 2)) * ok[:, :, None, None]
    return (clean > 0.5).float(), cm, g.max(1, keepdim=True).values
class Gen:
    def __init__(s, noise_regs, split="tr", seed=0):
        import dense_lib as DL
        s.rng = np.random.default_rng(seed); s.pg = pages.Pages(dev, split, realbg=False); s.N = {}; s.pos = {}
        for r in noise_regs:
            ne = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = torch.from_numpy(np.asarray(ne[:, :, ::4]).max(-1) > 0).to(dev)
            s.N[r] = torch.from_numpy(np.load(f"{S}/wtl/P0_{r}.npy").astype(np.float32)).to(dev); s.sus = getattr(s, "sus", {}); s.sus[r] = torch.from_numpy(np.load(IGNF.format(reg=r)).astype(np.float32)).to(dev) if IGNF else None; s.pos[r] = [(y, x) for y in range(0, 2049, 64) for x in range(0, 2049, 64) if ne[y:y + 1024:16, x:x + 1024:16].float().mean() > 0.98]
        s.regs = [r for r in noise_regs if s.pos[r]]
    def noise(s, B):
        out, sus = [], []
        for _ in range(B):
            r = s.regs[s.rng.integers(len(s.regs))]; y, x = s.pos[r][s.rng.integers(len(s.pos[r]))]; y = int(np.clip(y + s.rng.integers(-32, 33), 0, 2048)); x = int(np.clip(x + s.rng.integers(-32, 33), 0, 2048)); k = int(s.rng.integers(4)); fl = bool(s.rng.integers(2))
            for src, dst in ((s.N[r], out), (s.sus[r], sus)):
                if src is None: continue
                t = torch.rot90(src[y:y + 1024, x:x + 1024], k, (0, 1)); dst.append(t.flip(1) if fl else t)
        N = F.interpolate(torch.stack(out)[:, None], size=192, mode="area"); return N, (F.max_pool2d(F.interpolate(torch.stack(sus)[:, None], size=192, mode="area"), 7, 1, 3) > IGNT) if sus else torch.zeros_like(N, dtype=torch.bool)
    def batch(s, B=32, amp=None, weak=None):
        """-> X, clean, let, strength [B], ign [B,1,192,192] (suspected real ink in the noise, losses off there). amp: fixed additive strength (evaluation); weak=True: weak-map regime only (evaluation)."""
        b = s.pg.sample(B, out=192, L=None, rot=6.0, mirror=False, realbg_p=0.0); clean = b["clean"]; sig = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.5, clean, b["P"]); N, sus = s.noise(B)
        lo = 0.3 if GENV == "v2" else 0.08; a = torch.exp(torch.rand(B, 1, 1, 1, device=dev) * (math.log(1.5) - math.log(lo)) + math.log(lo)) if amp is None else torch.full((B, 1, 1, 1), float(amp), device=dev)
        if amp is not None: sig = clean
        Pm = N + a * pages.blur(sig, torch.rand(B, device=dev) + 0.5)
        if (GENV == "v2" and amp is None) or weak:
            inkm = (clean > 0.5).float(); cur = inkm; dep = torch.zeros_like(inkm)
            for _ in range(8): cur = -F.max_pool2d(-cur, 3, 1, 1); dep = dep + cur
            Pw = N + (torch.rand(B, 1, 1, 1, device=dev) * 0.8 + 0.4) * pages.blur(0.05 * inkm + 0.03 * dep, 0.7); wk = torch.ones(B, 1, 1, 1, device=dev, dtype=torch.bool) if weak else torch.rand(B, 1, 1, 1, device=dev) < 0.5
            Pm = torch.where(wk, Pw, Pm); a = torch.where(wk, torch.zeros_like(a), a); sus = sus & wk
        else: sus = sus & (a < 0.4)
        X = pages.soft_rank(Pm).view(B, 1, 192, 192); return X, clean, b["let"], a.view(B), sus & (clean < 0.2)
def loss_fn(net, X, clean, let, ign=None):
    zi, zc, zh = net(X); T, cm, g = targets(clean, let); wt = torch.ones(25, device=dev); wt[24] = 0.3
    w = torch.ones_like(T) if ign is None else 1 - ign.float(); w4 = F.avg_pool2d(w, 4) > 0.5
    li = (F.binary_cross_entropy_with_logits(zi, T, reduction="none") * w).sum() / w.sum() + dice_loss(torch.sigmoid(zi) * w, T * w); lc = F.cross_entropy(zc, torch.where(w4[:, 0], cm, torch.full_like(cm, 255)), weight=wt, ignore_index=255)
    lh = (F.binary_cross_entropy_with_logits(zh, g, reduction="none") * (1 + 9 * g) * w4.float()).mean(); return li + lc + 2 * lh, (float(li), float(lc), float(lh))
@torch.no_grad()
def synth_eval(net, gen, amps=("weak", 0.3, 0.6, 1.5) if GENV == "v2" else (0.1, 0.15, 0.2, 0.3, 0.6, 1.5), nb=6):
    """on generated frames (gen = held-out manuscripts): share of letters whose class is right at the letter centre, and ink Dice, per planting strength."""
    out = {}
    for a in amps:
        ok = n = 0; dc = []
        for _ in range(nb):
            X, clean, let, _, _ = gen.batch(32, amp=None if a == "weak" else a, weak=(a == "weak")); zi, zc, zh = net(X); v = (let[..., 4] >= 0) & (let[..., 0] >= 4) & (let[..., 0] < 188) & (let[..., 1] >= 4) & (let[..., 1] < 188)
            pc = F.softmax(zc, 1)[:, :24]; bi, li = torch.nonzero(v, as_tuple=True); cx = (let[bi, li, 0] / 4).long().clamp(0, 47); cy = (let[bi, li, 1] / 4).long().clamp(0, 47)
            pp = F.avg_pool2d(pc, 5, 1, 2)[bi, :, cy, cx].argmax(1); ok += int((pp == let[bi, li, 4].long()).sum()); n += len(bi); p = torch.sigmoid(zi) > 0.5; t = clean > 0.5; dc.append(float(2 * (p & t).sum() / ((p.sum() + t.sum()).clamp(min=1))))
        out[a] = (round(ok / max(n, 1), 3), round(float(np.mean(dc)), 3))
    return out
if __name__ == "__main__" and sys.argv[1] == "train":
    tag, regs = sys.argv[2], sys.argv[3].split(","); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 6000; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    torch.manual_seed(seed); np.random.seed(seed); gen = Gen(regs, "tr", seed); gva = Gen(regs, "va", seed + 1); net = LetterSeg(load=True).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-2); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=steps, pct_start=0.05); import time; t0 = time.time()
    for it in range(steps):
        net.train(); X, clean, let, _, ign = gen.batch(32)
        loss, parts = loss_fn(net, X, clean, let, ign); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0 or it == steps - 1:
            net.eval(); ev = synth_eval(net, gva, nb=2 if it < steps - 1 else 8); print(it, f"loss ink {parts[0]:.3f} class {parts[1]:.3f} centre {parts[2]:.4f} | held-out pages, strength: (letters right, ink Dice)", ev, f"{time.time() - t0:.0f}s", flush=True)
    torch.save(net.state_dict(), f"{O}/{tag}.pt"); json.dump(dict(tag=tag, noise=regs, steps=steps, synth={str(k): v for k, v in ev.items()}), open(f"{O}/{tag}_train.json", "w"))
