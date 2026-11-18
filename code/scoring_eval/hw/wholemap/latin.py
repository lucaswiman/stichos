"""Greek-versus-Latin-only contrast (user suggestion, 2026-11-18): is the letter-likeness of a map specific to Greek letter shapes?
A small head on the frozen letter classifier's features is trained to tell font-rendered Greek capitals from font-rendered capitals that
exist only in Latin. Both sides come from the same fonts and the same thick-stroke degradation, so the contrast is letter shape, not style.
Because scores must ignore rotation and mirroring, Latin letters that are turned or flipped Greek letters are left out (L, V, W, U, ...):
Latin-only set = D F G J Q R S.  Greek set = the 24 capitals (C stands in for lunate sigma, lower-case omega shape included).
Then, for whole maps: Greek evidence = mean over windows of letter-share x (1 - p_latin), Latin-only evidence = letter-share x p_latin.
usage: latin.py  -> outputs/scoring_eval/HW/wholemap/latin.md, latin_heads.pt"""
import sys, os, glob, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import wm, pages
R = wm.R; dev = wm.dev; O = f"{R}/outputs/scoring_eval/HW/wholemap"; out = []; P_ = lambda s="": (out.append(s), print(s, flush=True))
GREEK = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡCΤΥΦΧΨΩω"); LATIN = list("DFGJQRS")
def glyph(font, ch, size=72):
    im = Image.new("L", (160, 160), 0); d = ImageDraw.Draw(im); bb = d.textbbox((0, 0), ch, font=font); d.text((80 - (bb[0] + bb[2]) / 2, 80 - (bb[1] + bb[3]) / 2), ch, fill=255, font=font); return np.array(im)
fonts = []
for f in sorted(glob.glob("/usr/share/fonts/truetype/**/*.ttf", recursive=True)):
    if not any(k in f for k in ("dejavu", "liberation", "freefont", "Noto", "noto", "Gentium", "ubuntu", "Ubuntu", "lato", "Lato", "Carlito", "croscore", "open-sans", "roboto", "Roboto")) or "Emoji" in f or "CJK" in f: continue
    try:
        ft = ImageFont.truetype(f, 72); tofu = glyph(ft, chr(0x10FFFE))
        if all(not np.array_equal(glyph(ft, c), tofu) and glyph(ft, c).sum() > 0 for c in "ΩΨΞΔQR"): fonts.append(f)
    except Exception: pass
P_(f"fonts with real Greek and Latin capitals: {len(fonts)}"); rng = np.random.default_rng(0); perm = rng.permutation(len(fonts)); va_f = set(perm[: max(3, len(fonts) // 5)].tolist())
bank, lab, isva = [], [], []
for i, f in enumerate(fonts):
    ft = ImageFont.truetype(f, 72)
    for ch in GREEK + LATIN:
        g = glyph(ft, ch); ys, xs = np.nonzero(g > 60)
        if len(ys) == 0: continue
        h = ys.max() - ys.min() + 1; s = 57.0 / h; g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); c = np.zeros((128, 128), np.uint8); hh, ww = min(g.shape[0], 128), min(g.shape[1], 128); y0, x0 = (g.shape[0] - hh) // 2, (g.shape[1] - ww) // 2
        c[(128 - hh) // 2:(128 - hh) // 2 + hh, (128 - ww) // 2:(128 - ww) // 2 + ww] = g[y0:y0 + hh, x0:x0 + ww]; bank.append(c); lab.append(ch in LATIN); isva.append(i in va_f)
BANK = torch.from_numpy(np.stack(bank)).to(dev).float() / 255; LAB = torch.tensor(lab, device=dev).float(); ISVA = torch.tensor(isva, device=dev); P_(f"glyph bank {tuple(BANK.shape)}, Latin-only share {float(LAB.mean()):.2f}, held-out fonts {len(va_f)}")
pg = pages.Pages(dev, "va", realbg=False); ms = wm.load_letters()
def sample(idx):
    B = len(idx); x = BANK[idx][:, None]; th = (torch.randint(0, 4, (B,), device=dev) * 90 + (torch.rand(B, device=dev) * 40 - 20)) * math.pi / 180; z = 0.85 + 0.3 * torch.rand(B, device=dev); fl = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    c, s = torch.cos(th) / z, torch.sin(th) / z; A = torch.stack([torch.stack([c * fl, -s, (torch.rand(B, device=dev) - 0.5) * 0.2], 1), torch.stack([s * fl, c, (torch.rand(B, device=dev) - 0.5) * 0.2], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False)
    x = torch.sigmoid((pages.blur(x, pg.U(B, 1.5, 4.5)) - pg.U(B, 0.2, 0.45).view(B, 1, 1, 1)) / 0.04)          # stroke thickness varies, thick and rounded like ink maps
    return pages.soft_rank(pg.degrade(x, pg.U(B, 0, 0.9)))
@torch.no_grad()
def feat(m, x): return m.avgpool(m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1((x.repeat(1, 3, 1, 1) - 0.45) / 0.25)))))))))[:, :, 0, 0]
TR = torch.nonzero(~ISVA)[:, 0]; VA = torch.nonzero(ISVA)[:, 0]; heads = []
for mi, m in enumerate(ms):
    torch.manual_seed(mi); np.random.seed(mi); h = nn.Linear(512, 1).to(dev); opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=1e-3); pw = (1 - LAB[TR].mean()) / LAB[TR].mean()
    for step in range(1200):
        i = TR[torch.randint(0, len(TR), (96,), device=dev)]; loss = F.binary_cross_entropy_with_logits(h(feat(m, sample(i)))[:, 0], LAB[i], pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step()
    heads.append(h)
torch.save([h.state_dict() for h in heads], f"{O}/latin_heads.pt")
@torch.no_grad()
def p_latin_crops(x): return torch.stack([torch.sigmoid(h(feat(m, x))[:, 0]) for m, h in zip(ms, heads)]).mean(0)
torch.manual_seed(7); np.random.seed(7); pv, yv = [], []
for _ in range(8): pv.append(p_latin_crops(sample(VA))); yv.append(LAB[VA])
pv, yv = torch.cat(pv), torch.cat(yv); from sklearn.metrics import roc_auc_score
P_(f"held-out fonts: AUROC Latin-only vs Greek {roc_auc_score(yv.cpu().numpy(), pv.cpu().numpy()):.3f}; mean p_latin on Greek {float(pv[yv == 0].mean()):.2f}, on Latin-only {float(pv[yv == 1].mean()):.2f}")
z = np.load(f"{R}/data/greek_htr/homercomp_crops128.npz"); Xv = torch.from_numpy(z["Xva"][:1500]).to(dev).float()[:, None] / 255; inv = 1 - Xv; ink = (inv - pages.blur(inv, 11.0)).clamp(min=0); ink = ink / (torch.quantile(ink.view(len(ink), -1), 0.995, dim=1).view(-1, 1, 1, 1) + 1e-3)
xr = torch.sigmoid((pages.blur(torch.sigmoid((ink.clamp(0, 1) - 0.35) / 0.06), 3.0) - 0.3) / 0.04); pr = torch.cat([p_latin_crops(pages.soft_rank(pg.degrade(xr[i:i + 256], pg.U(len(xr[i:i + 256]), 0, 0.5)))) for i in range(0, len(xr), 256)])
P_(f"real handwritten Greek letters (HomerComp held-out, same degradation): mean p_latin {float(pr.mean()):.2f}, share called Latin-only (p > 0.5) {float((pr > 0.5).float().mean()):.2f}")
@torch.no_grad()
def map_measures(Pm):
    S = wm.norm_map(torch.from_numpy(np.ascontiguousarray(Pm)).to(dev)); best = None
    for v in wm.views(S):
        g = l = e = 0
        for m, h in zip(ms, heads):
            x = (v.repeat(1, 3, 1, 1) - 0.45) / 0.25; f = F.avg_pool2d(m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))))), 4, 1)
            ev = 1 - F.softmax(F.conv2d(f, m.fc.weight[:, :, None, None], m.fc.bias), 1)[:, 24]; pl = torch.sigmoid(F.conv2d(f, h.weight[:, :, None, None], h.bias))[:, 0]
            e = e + ev.mean() / len(ms); g = g + (ev * (1 - pl)).mean() / len(ms); l = l + (ev * pl).mean() / len(ms)
        if best is None or float(e) > best[0]: best = (float(e), float(g), float(l))
    return best
A2 = f"{R}/outputs/scorer_loss/A2"; canon = cv2.resize(cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
P_(); P_("| map (3 cm Scroll 1 region) | letter share | Greek evidence | Latin-only evidence | Latin-only as share of the two |"); P_("|---|---|---|---|---|")
def row(name, Pm): e, g, l = map_measures(cv2.resize(Pm, (562, 562), interpolation=cv2.INTER_AREA)); P_(f"| {name} | {e:.3f} | {g:.3f} | {l:.3f} | {l / (g + l):.3f} |")
row("standard Scroll 1 model", canon); row("weak model before adaptation", np.load(f"{A2}/none/map000.npy").astype(np.float32))
for a, k, n in (("i5_s0", 100, "Idea 5 gradient, seed 0"), ("i5_s1", 100, "Idea 5 gradient, seed 1"), ("i5_s2", 100, "Idea 5 gradient, seed 2"), ("i5_s3", 100, "Idea 5 gradient, seed 3 (collapsed)"), ("oracle_s0", 100, "real labels"), ("pl_s1", 100, "pseudo-labels"), ("d3_s1", 100, "earlier scorer gradient (streaks)"), ("ent_s0", 100, "entropy loss (collapsed)")):
    if os.path.exists(f"{A2}/{a}/map{k:03d}.npy"): row(f"after 100 steps: {n}", np.load(f"{A2}/{a}/map{k:03d}.npy").astype(np.float32))
rg = np.random.default_rng(0); b = canon.reshape(96, 32, 96, 32).swapaxes(1, 2).reshape(-1, 32, 32); row("standard model, 32 px blocks shuffled", b[rg.permutation(len(b))].reshape(96, 96, 32, 32).swapaxes(1, 2).reshape(3072, 3072))
open(f"{O}/latin.md", "w").write("\n".join(out) + "\n")
