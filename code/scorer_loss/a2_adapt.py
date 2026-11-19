"""A2 adaptation arms. usage: a2_adapt.py --loss d3|d2raw|pl|ent|oracle|pplf|pplp [--null] [--seed 0] [--steps 100] [--tag X] [--smoke] [--cleaner v2]
Regulariser options (2026-11-18): --cons L coarse agreement with the starting map (any loss); --spec L spectral term (reg_terms.py);
--i5w W adds W x (minus the Idea 5 value) to another loss (e.g. pl); --loss spec = no base loss, only the mean-probability penalty plus the options.
i5 (added 2026-11-18): gradient ascent on the Idea 5 score (frozen letter-classifier backbones + linear heads trained on real windows and a
generated degradation ordering; code/scoring_eval/hw/idea5), same recipe as the d3 arm (random affine, mean-probability penalty).
pplf / pplp (added 2026-11-18): pseudo-labels passed through the handwriting cleaner (code/scoring_eval/hw/idea4). pplf = the plain
pseudo-labels, but confident ink the cleaner rejects becomes background and only ink it accepts stays ink; pplp = labels taken from the
cleaned map alone.
Saves trainable state at steps 10,25,50,100 to outputs/scorer_loss/A2/<arm>/stepNNN.pt (maps/metrics: a2_eval.py).  Trains on ADAPT (cols 0..1535) only."""
import sys, json, time, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
import l3_train
ap = argparse.ArgumentParser(); ap.add_argument("--loss", required=True); ap.add_argument("--null", action="store_true"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=100); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--tag", default=""); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cleaner", default="v2"); ap.add_argument("--i5tag", default="idea5_linear"); ap.add_argument("--cons", type=float, default=0.0); ap.add_argument("--side", default="left"); ap.add_argument("--spec", type=float, default=0.0); ap.add_argument("--i5w", type=float, default=0.0); ap.add_argument("--tv", type=float, default=0.0); ap.add_argument("--fib", type=float, default=0.0); a = ap.parse_args()
if a.smoke: a.steps = 2
arm = f"{a.loss}{'_null' if a.null else ''}_s{a.seed}{a.tag}"; od = f"{A2}/{arm}" + ("_smoke" if a.smoke else ""); import os; os.makedirs(od, exist_ok=True)
CK = (10, 25, 50, 100) if not a.smoke else (1, 2)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); trng = torch.Generator(device="cuda"); trng.manual_seed(1000 + a.seed)
ct, ink, sup, canon, pub = load_data(); SL = slice(0, HALF) if a.side == "left" else slice(HALF, 2 * HALF)   # --side right: adapt on the right half instead (swapped-halves check)
ct = ct[:, SL].copy(); ink, sup = ink[:, SL], sup[:, SL]
if a.null: ct, ink, sup = shuf64(ct), shuf64(ink), shuf64(sup)
v = to_vol(ct); model, tp = load_model(); train_p = [p for _, p in tp]; print("trainable", sum(p.numel() for p in train_p), flush=True)
# source (step-0) map of ADAPT, computed once with the source weights (same for null arm on its own shuffled input)
Psrc, Zsrc = full_map(model, v, True); Psrc_t = torch.from_numpy(Psrc).cuda()
L = load_ens("L", [f"{D3}/L{i}.pt" for i in range(3)]) if a.loss in ("d3",) else None
D2 = load_d2("a", (0, 1, 2)) if a.loss == "d2raw" else None
import reg_terms as RT
if a.loss == "i5" or a.i5w > 0:
    # --i5tag picks the scorer: idea5_linear (letter-classifier backbone), idea5_linear_imagenet, idea5_linear_random (controls)
    import torchvision, torch.nn as nn, os
    sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); import hw_model as HW
    bb = "imagenet" if "_imagenet" in a.i5tag else ("random" if "_random" in a.i5tag else "letter")
    class I5(nn.Module):
        def __init__(s_, f, ck):
            super().__init__(); torch.manual_seed(f); m = torchvision.models.resnet18(weights=None)
            if bb == "letter": c = torch.load(HW.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
            elif bb == "imagenet": m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"), map_location="cpu"))
            m.fc = nn.Identity(); s_.m = m; s_.h = nn.Linear(512, 1); s_.h.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/idea5/{a.i5tag}_head{f}.pt"))
        def forward(s_, x): return s_.h(s_.m((x.repeat(1, 3, 1, 1) - 0.45) / 0.25))
    I5E = Ens("D2", [I5(f, ck).to(dev) for f, ck in enumerate(HW.LETTER)]); torch.manual_seed(a.seed)
if a.loss in ("pplf", "pplp"):
    sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/idea4")
    import pages; from cleaner import Cleaner
    CL = Cleaner(load=False).cuda().eval(); CL.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/idea4/cleaner_{a.cleaner}.pt"))
    @torch.no_grad()
    def clean_map(Ps):   # 1024 px source-probability frame -> cleaned frame (8 dihedral views averaged), 1024 px
        S = pages.soft_rank(F.interpolate(Ps[None, None].float(), size=192, mode="area")); acc = 0
        for k in range(4):
            for fl in (False, True):
                v = torch.rot90(S, k, (2, 3)); v = v.flip(3) if fl else v
                with torch.autocast("cuda", dtype=torch.bfloat16): c = torch.sigmoid(CL(v).float())
                c = c.flip(3) if fl else c; acc = acc + torch.rot90(c, -k, (2, 3))
        return F.interpolate(acc / 8, size=1024, mode="bilinear", align_corners=False)[0, 0]
y_lab = torch.from_numpy(np.where(sup > 0, np.where(ink > 0, 2, 1), 0).astype(np.uint8)).cuda()
if a.loss == "oracle":
    cand = np.array([(y, x) for y in range(0, 3072 - 127, 64) for x in range(0, HALF - 127, 64) if (sup[y:y + 128, x:x + 128] > 0).sum() >= 600]); print("oracle cands", len(cand))
opt = torch.optim.Adam(train_p, lr=a.lr); log = []; t0 = time.time(); skipped = 0
def penalty(P, Pmean_src): return 10 * F.relu((P.mean() - Pmean_src).abs() - 0.05) ** 2
def cons_term(P, Ps, sig=20.0):
    """Coarse agreement (--cons): at a scale of about a third of a letter the adapted map must keep its ink where the starting map had it.
    Both frames are reduced to 192 px, their difference is low-passed (sigma 20 px, about 1 mm) and its mean square is divided by the
    variance of the low-passed starting map. Detail inside that envelope (stroke shape) is free; new ink in empty areas is not."""
    d = F.adaptive_avg_pool2d(P[None, None], 192) - F.adaptive_avg_pool2d(Ps[None, None], 192); b = F.adaptive_avg_pool2d(Ps[None, None], 192)
    return lowpass(d, sig).pow(2).mean() / lowpass(b - b.mean(), sig).pow(2).mean().clamp(min=1e-6)
for step in range(1, a.steps + 1):
    fy, fx, ph = frame_plan(rng)                      # same frame sequence in every arm (same seed)
    if a.loss == "oracle":
        sel = cand[rng.integers(0, len(cand), 32)]; xs, ys = [], []
        for y, x in sel:
            c = v[:, y + 128:y + 256, x + 128:x + 256]; l = y_lab[y:y + 128, x:x + 128]; k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2))
            c = torch.rot90(c, k, (1, 2)); l = torch.rot90(l, k, (0, 1))
            if fl: c = c.flip(2); l = l.flip(1)
            xs.append(c); ys.append(l)
        x = teacher_model.robust_mad(torch.stack(xs).float()[:, None])
        with torch.autocast("cuda", dtype=torch.bfloat16): z = model(x)
        loss = l3_train.loss_fn(z, torch.stack(ys))
    else:
        rot, flip = (int(rng.integers(0, 4)), bool(rng.integers(0, 2))) if a.loss in ("pl", "pplf", "pplp") else (0, False)
        z = frame_logits(model, v, fy, fx, ph, rot, flip); P = z.sigmoid(); Ps = Psrc_t[fy:fy + 1024, fx:fx + 1024]
        if a.loss in ("d3", "d2raw", "i5"):
            g = rand_aff(1, smin=0.85, smax=1.0, shift=0.08, g=trng); Pa = affine(P[None, None], **g)[:, 0]
            ens = L if a.loss == "d3" else (I5E if a.loss == "i5" else D2)
            bad = invalid_frames(F.adaptive_avg_pool2d(Pa[None], 192)[0])[0] if a.loss in ("d3", "i5") else torch.zeros((), dtype=torch.bool)
            if bool(bad): skipped += 1; loss = (P.mean() * 0)
            else: loss = -ens.value(Pa)[0] + (penalty(P, Ps.mean()) if a.loss in ("d3", "i5") else 0) + (a.cons * cons_term(P, Ps) if a.cons > 0 else 0)
        elif a.loss == "ent": loss = -(P * torch.log(P + 1e-6) + (1 - P) * torch.log(1 - P + 1e-6)).mean() + 10 * (P.mean() - Ps.mean()) ** 2
        elif a.loss == "pl":
            q = torch.quantile(Ps.flatten()[::7], torch.tensor([0.60, 0.88], device="cuda")); yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda"); yl[Ps <= q[0]] = 1; yl[Ps >= q[1]] = 2
            loss = l3_train.loss_fn(z[None, None], yl[None])
        elif a.loss in ("pplf", "pplp"):
            c = clean_map(Ps); q = torch.quantile(Ps.flatten()[::7], torch.tensor([0.60, 0.88], device="cuda")); yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda")
            if a.loss == "pplf": yl[Ps <= q[0]] = 1; yl[(Ps >= q[1]) & (c >= 0.5)] = 2; yl[(Ps >= q[1]) & (c < 0.15)] = 1
            else: yl[c <= 0.1] = 1; yl[c >= 0.6] = 2
            loss = l3_train.loss_fn(z[None, None], yl[None]); log_extra = dict(ink_frac=float((yl == 2).float().mean()), bg_frac=float((yl == 1).float().mean()))
        elif a.loss == "spec": loss = penalty(P, Ps.mean())
        if a.spec > 0: loss = loss + a.spec * RT.spec_term(P)
        if a.tv > 0: loss = loss + a.tv * RT.tv_term(P, Ps)
        if a.fib > 0: loss = loss + a.fib * RT.fib_term(P, Ps)
        if a.cons > 0 and a.loss != "i5": loss = loss + a.cons * cons_term(P, Ps)
        if a.i5w > 0 and a.loss != "i5":
            g_ = rand_aff(1, smin=0.85, smax=1.0, shift=0.08, g=trng); loss = loss + a.i5w * (-I5E.value(affine(P[None, None], **g_)[:, 0])[0])
    opt.zero_grad(); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(train_p, 1.0)); opt.step()
    log.append(dict(step=step, loss=float(loss.detach()), gnorm=gn, meanP=float(torch.sigmoid(z).mean()) if a.loss != "oracle" else None))
    if step % 5 == 0 or step < 3: print(step, f"loss {float(loss.detach()):+.3f} gnorm {gn:.3f} {time.time()-t0:.0f}s", flush=True)
    if step in CK: torch.save({n_: p.detach().cpu() for n_, p in tp}, f"{od}/step{step:03d}.pt")
json.dump(dict(arm=arm, args=vars(a), skipped_invalid=skipped, log=log, peak_gb=torch.cuda.max_memory_allocated() / 2**30, secs=time.time() - t0), open(f"{od}/train.json", "w"), indent=1)
print("peak GB", torch.cuda.max_memory_allocated() / 2**30, "skipped", skipped)
