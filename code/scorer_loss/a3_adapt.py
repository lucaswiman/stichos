"""A3: adapt public 9um model on ADAPT frames' CT of other scrolls. usage: a3_adapt.py --loss i5|pl [--cons 3] [--null] --seed S [--smoke]
Eval (full-frame e6 maps of all 48 frames) at steps 0,10,25,50,100 -> A3/<run>/mapNNN.npy, metrics.json."""
import sys, json, time, argparse, shutil
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a3_common import *
import l3_train, torchvision, torch.nn as nn
ap = argparse.ArgumentParser(); ap.add_argument("--loss", required=True); ap.add_argument("--cons", type=float, default=0.0); ap.add_argument("--null", action="store_true")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=100); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--spec", type=float, default=0.0); ap.add_argument("--i5w", type=float, default=0.0); ap.add_argument("--tv", type=float, default=0.0); ap.add_argument("--fib", type=float, default=0.0); ap.add_argument("--tag", default=""); a = ap.parse_args()
if a.smoke: a.steps = 2
EMA = float(os.environ.get("A3_EMA", 0)); LR = float(os.environ.get("A3_LR", 1e-3))   # A3_EMA=0.9: also evaluate a moving average of the weights, saved as run <name><tag>_ema_s<seed>
name = ("i5cons" if a.cons > 0 else "i5") if a.loss == "i5" else a.loss
run = f"{name}{a.tag}{'_null' if a.null else ''}_s{a.seed}" + ("_smoke" if a.smoke else ""); od = f"{A3}/{run}"; os.makedirs(od, exist_ok=True)
CK = (10, 25, 50, 100) if not a.smoke else (1, 2)
ode = f"{A3}/{name}{a.tag}_ema_s{a.seed}" + ("_smoke" if a.smoke else "")
if EMA > 0: os.makedirs(ode, exist_ok=True)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); trng = torch.Generator(device="cuda"); trng.manual_seed(1000 + a.seed)
regs = regions(); model, tp = load_public(); train_p = [p for _, p in tp]; Psrc_all = np.load(f"{A3}/map_src.npy")
import reg_terms as RT   # regulariser options added 2026-11-18: --spec, --i5w, --cons for any loss, --loss spec
if a.loss == "i5" or a.i5w > 0:
    sys.path.insert(0, f"{R}/code/scoring_eval/hw"); import hw_model as HW
    class I5(nn.Module):
        def __init__(s_, f, ck):
            super().__init__(); torch.manual_seed(f); m = torchvision.models.resnet18(weights=None)
            c = torch.load(HW.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
            m.fc = nn.Identity(); s_.m = m; s_.h = nn.Linear(512, 1); s_.h.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/idea5/idea5_linear_head{f}.pt"))
        def forward(s_, x): return s_.h(s_.m((x.repeat(1, 3, 1, 1) - 0.45) / 0.25))
    I5E = Ens("D2", [I5(f, ck).to(dev) for f, ck in enumerate(HW.LETTER)]); torch.manual_seed(a.seed)
vols = {i: train_vol(shuf_region(regs[i], 100 + i) if a.null else regs[i]) for i in ADAPT}
def penalty(P, Pm): return 10 * F.relu((P.mean() - Pm).abs() - 0.05) ** 2
def cons_term(P, Ps, sig=20.0):
    d = F.adaptive_avg_pool2d(P[None, None], 192) - F.adaptive_avg_pool2d(Ps[None, None], 192); b = F.adaptive_avg_pool2d(Ps[None, None], 192)
    return lowpass(d, sig).pow(2).mean() / lowpass(b - b.mean(), sig).pow(2).mean().clamp(min=1e-6)
def evaluate(step, od=od):
    if step == 0: P = Psrc_all
    else: P = eval_maps(model, regs)
    np.save(f"{od}/map{step:03d}.npy", P.astype(np.float16)); apv = metrics(P); r = dict(step=step, ap=apv.tolist(), ink=float((P.astype(np.float32) > 0.5).mean()))
    return r
ev = [evaluate(0)]; opt = torch.optim.Adam(train_p, lr=LR); log = []; ema = {n_: p.detach().clone() for n_, p in tp} if EMA > 0 else None; eve = [evaluate(0, ode)] if EMA > 0 else []
def eval_ema(step):
    cur = {n_: p.detach().clone() for n_, p in tp}
    for n_, p in tp: p.data.copy_(ema[n_])
    r = evaluate(step, ode)
    for n_, p in tp: p.data.copy_(cur[n_])
    return r
skipped = 0; t0 = time.time()
for step in range(1, a.steps + 1):
    fi = ADAPT[int(rng.integers(0, len(ADAPT)))]; ph = rng.integers(0, 128, 2)
    rot, flip = (int(rng.integers(0, 4)), bool(rng.integers(0, 2))) if a.loss == "pl" else (0, False)
    z = frame_logits(model, vols[fi], 64, 64, ph, rot, flip); P = z.sigmoid(); Ps = torch.from_numpy(Psrc_all[fi].astype(np.float32)).cuda(); M = torch.from_numpy(VAL[fi]).cuda()
    if a.loss == "i5":
        g = rand_aff(1, smin=0.85, smax=1.0, shift=0.08, g=trng); Pa = affine(P[None, None], **g)[:, 0]; Ma = affine(M[None, None].float(), **g)[:, 0] > 0.5
        bad = bool(invalid_frames(F.adaptive_avg_pool2d(Pa[None], 192)[0], F.adaptive_avg_pool2d(Ma[None].float(), 192)[0] > 0.5)[0])
        if bad: skipped += 1; loss = P.mean() * 0
        else:
            Pm = P[M].mean(); Psm = Ps[M].mean()
            loss = -I5E.value(Pa, Ma)[0] + 10 * F.relu((Pm - Psm).abs() - 0.05) ** 2 + (a.cons * cons_term(P * M, Ps * M) if a.cons > 0 else 0)
    elif a.loss == "pl":
        q = torch.quantile(Ps[M].flatten()[::7], torch.tensor([0.60, 0.88], device="cuda")); yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda"); yl[(Ps <= q[0]) & M] = 1; yl[(Ps >= q[1]) & M] = 2
        loss = l3_train.loss_fn(z[None, None], yl[None])
    else: loss = 10 * F.relu((P[M].mean() - Ps[M].mean()).abs() - 0.05) ** 2        # --loss spec: only the mean-probability penalty, plus the options below
    if a.spec > 0: loss = loss + a.spec * RT.spec_term(P * M, M)
    if a.tv > 0: loss = loss + a.tv * RT.tv_term(P, Ps)
    if a.fib > 0: loss = loss + a.fib * RT.fib_term(P, Ps)
    if a.cons > 0 and a.loss != "i5": loss = loss + a.cons * cons_term(P * M, Ps * M)
    if a.i5w > 0 and a.loss != "i5":
        g_ = rand_aff(1, smin=0.85, smax=1.0, shift=0.08, g=trng); loss = loss + a.i5w * (-I5E.value(affine(P[None, None], **g_)[:, 0], affine(M[None, None].float(), **g_)[:, 0] > 0.5)[0])
    opt.zero_grad(); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(train_p, 1.0)); opt.step()
    log.append(dict(step=step, frame=fi, loss=float(loss.detach()), gnorm=gn)); 
    if step % 5 == 0 or step < 3: print(step, f"loss {float(loss.detach()):+.3f} gnorm {gn:.3f} {time.time()-t0:.0f}s", flush=True)
    if ema is not None:
        for n_, p in tp: ema[n_].mul_(EMA).add_(p.detach(), alpha=1 - EMA)
    if step in CK:
        ev.append(evaluate(step))
        if ema is not None: eve.append(eval_ema(step))
def summarise(ev, od, run):
  res = []
  for e in ev:
      ap_ = np.array(e["ap"]); b = np.array(ev[0]["ap"]); d = dict(step=e["step"], ink=e["ink"], hold=float(ap_[HOLD].mean()), adapt=float(ap_[ADAPT].mean()), hold_improved=int((ap_[HOLD] > b[HOLD]).sum()))
      for s in ("0814", "0841", "0009B"):
          h = [i for i in HOLD if SCROLL[i] == s]; ad = [i for i in ADAPT if SCROLL[i] == s]; d[f"hold_{s}"] = float(ap_[h].mean()); d[f"adapt_{s}"] = float(ap_[ad].mean()); d[f"improved_{s}"] = int((ap_[h] > b[h]).sum())
      d["ap"] = e["ap"]; res.append(d); print({k: v for k, v in d.items() if k != "ap"})
  json.dump(dict(run=run, args=vars(a), skipped=skipped, log=log, eval=res, secs=time.time() - t0), open(f"{od}/metrics.json", "w"), indent=1)
summarise(ev, od, run)
if EMA > 0: summarise(eve, ode, os.path.basename(ode))
