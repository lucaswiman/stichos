"""A2 adaptation arms. usage: a2_adapt.py --loss d3|d2raw|pl|ent|oracle|pplf|pplp [--null] [--seed 0] [--steps 100] [--tag X] [--smoke] [--cleaner v2]
Regulariser options (2026-11-18): --cons L coarse agreement with the starting map (any loss); --spec L spectral term (reg_terms.py);
--i5w W adds W x (minus the Idea 5 value) to another loss (e.g. pl); --loss spec = no base loss, only the mean-probability penalty plus the options.
i5 (added 2026-11-18): gradient ascent on the Idea 5 score (frozen letter-classifier backbones + linear heads trained on real windows and a
generated degradation ordering; code/scoring_eval/hw/idea5), same recipe as the d3 arm (random affine, mean-probability penalty).
ls (added 2026-11-19, user request: hook the letter model into ink training, with a preference for a diversity of characters): the frame's
ink map goes through the frozen LetterSeg model (code/letters_truth/letterseg.py, --lstag) and the loss is built from its outputs:
  --lsctr  minus the mean of its 40 strongest letter-centre responses in the frame (more, clearer letters)
  --lscert entropy of the letter it names at each place it takes for a letter (definite letters, not smears)
  --lsdiv  KL from the running mix of letters it reads to Greek letter frequencies (a weave pattern read as H, Pi, T over and over is penalised)
  --lsfdiv mean cosine similarity between LetterSeg's internal features at the letter centres it finds in the frame (up to 16 peaks): low when
           the letters have different shapes, high (0.86-0.89) on mesh and on the weak map, 0.66 on the standard map (diversity of shapes, not names)
  --lslab  ordinary ink loss on the pixels LetterSeg traces (ink >= 0.6, background <= 0.1) on the current map (--lssrc: on the starting map)
  --lsand T   keep a traced ink label only where the current map already has P >= T (sharper, more precise ink labels)
  --lsgate Q  train only on frames in the top fraction Q of the half by the STARTING map's share of pixels above 0.5 (label-free density gate;
             LetterSeg traces ~9% of every frame as ink whatever the true density, so its tracing is wrong on sparse frames; trace_quality.py)
plus the usual limit on the map's mean ink. Arm name ls_s<seed><tag>.
  --lsarr W  arrangement contrast (2026-11-19): W x (centre strength of the frame with the ink model's own 128 px tiles shuffled, minus centre
           strength of the frame as it is). Both frames hold exactly the same tile outputs, so anything the letter model likes inside single
           tiles (mesh drawn as strokes: arrange_probe.py) cancels; only letters, which span several tiles, count. --lsarrn N shuffles per step.
Anchor on known-good labels (added 2026-11-19, user proposal: "penalise failing to recognise a randomly selected letter from the training
data correctly ... pick the right ink out of this known-good label"). Every step, besides the term on the unlabelled Scroll 1 frame, the SAME
weights are also run on hand-labelled letters of the three other scrolls (the weak model's own training tiles) and charged for getting them wrong:
  --anch W     ordinary ink loss on 32 labelled 128 px crops (letters traced by hand, each with a ring of labelled background)
  --anchlet W  the letter model must read those letters correctly from the ink model's map: the tile's map (512 px -> 96 px, rank-normalised
               like a Scroll 1 frame) goes through the frozen LetterSeg, and on the labelled area (a) its traced ink must equal the hand
               label, (b) the letter it names and (c) its centre response must equal what it reads from the clean hand label itself
  --anchn N    number of labelled tiles held on the GPU (default 240)
  --anchbal B  balance the two gradients (user, 2026-11-19: the target gradient was 10-100x the anchor's): the target term's gradient and the
               anchor's are each scaled to length 1 and added as target + B x anchor, instead of adding the losses
  --anchproj   with --anchbal: first remove from the target gradient its component against the anchor gradient (only when they conflict)
Use --loss spec for the anchor alone (no handwriting gradient on the target), --loss ls or i5 for anchor + gradient.
pplf / pplp (added 2026-11-18): pseudo-labels passed through the handwriting cleaner (code/scoring_eval/hw/idea4). pplf = the plain
pseudo-labels, but confident ink the cleaner rejects becomes background and only ink it accepts stays ink; pplp = labels taken from the
cleaned map alone.
Stabilisers (2026-11-18, third batch): --ema D also saves an exponential moving average of the trainable weights (decay D) as run <arm>_ema;
--nfr N averages the gradient over N frames per step; --eqv W adds W x the squared difference between the frame's map and the map from a
turned / mirrored copy of the same CT (turned back), relative to the starting map's variance; --gest W (with --loss i5) works on 1.5 cm
frames and ascends the lesser of the two standardised improvements, Idea 5 on 1 cm crops and the gestalt scorer on the whole frame
("patch and gestalt must agree"), W = softness of the minimum; --same makes the coarse-agreement anchor the starting MODEL's map of the
same frame through the same tiling (zero at step 0) instead of the blended starting map (which differs from any tiled frame by a 1.2 mm tile grid).
--adv LR (with --loss i5; fourth batch): the Idea 5 heads keep learning during the adaptation (Adam, rate LR), as a discriminator:
after every model step they take one step on (a) their original real-window loss (text / no text), (b) real text windows -> handwriting,
(c) the adapting model's own recent frames (last 16) -> not handwriting. The backbones stay frozen. Whatever the model invents to raise the
score is then marked down. The final heads are saved as adv_heads.pt; evaluation and stopping use the original, unchanged scorers.
--sel Q (with an Idea 5 loss): train only on frames whose STARTING map is in the top fraction Q of the half by Idea 5 value ("adapt where
the scorer already sees writing"). Reason: weights adapted on region 1 improve region 2 as much as region 1, but the gradient computed on
region 2's left half, where half the frames of the starting map are noise, leads nowhere or to collapse (why_cross.py, why_frames.py).
--weave W: penalty on copying the CT's fibre weave into the map (weave_copy.py). The collapse of the Idea 5 gradient is a model that draws
the weave as strokes; such maps correlate 0.3-0.6 with band-passed CT, starting maps and the standard model's map under 0.1. Per frame the
map (4x4 pooled) is correlated with the 12 weave images of that frame; penalty = W x 30 x sum of relu(|corr| - allowed)^2, where allowed
is the starting map's own |corr| on that frame (at least 0.10): only growth of weave-copying is charged.
--loss oracle --nlet K (bitter-lesson batch): simulated labels. K letter-sized boxes (4 mm) are placed on text in the adapted half and labelled
from the standard model's map (ink where it is above 0.5, background below 0.2), standing in for a person confirming K letters. --nlet -1 =
the whole half labelled this way. Without --nlet the oracle uses the real hand labels (3-5 letters per half). Arm name oracle_s<seed>_n<K>.
Saves trainable state at steps 10,25,50,100 to outputs/scorer_loss/A2/<arm>/stepNNN.pt (maps/metrics: a2_eval.py).  Trains on ADAPT (cols 0..1535) only."""
import sys, json, time, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
import l3_train
ap = argparse.ArgumentParser(); ap.add_argument("--loss", required=True); ap.add_argument("--null", action="store_true"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=100); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--tag", default=""); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cleaner", default="v2"); ap.add_argument("--i5tag", default="idea5_linear"); ap.add_argument("--cons", type=float, default=0.0); ap.add_argument("--side", default="left"); ap.add_argument("--spec", type=float, default=0.0); ap.add_argument("--i5w", type=float, default=0.0); ap.add_argument("--tv", type=float, default=0.0); ap.add_argument("--fib", type=float, default=0.0)
ap.add_argument("--labfile", default=""); ap.add_argument("--lsarr", type=float, default=0.0); ap.add_argument("--lsarrn", type=int, default=2); ap.add_argument("--anch", type=float, default=0.0); ap.add_argument("--anchlet", type=float, default=0.0); ap.add_argument("--anchn", type=int, default=240); ap.add_argument("--anchbal", type=float, default=0.0); ap.add_argument("--anchproj", action="store_true"); ap.add_argument("--lsgate", type=float, default=0.0); ap.add_argument("--lsand", type=float, default=0.0); ap.add_argument("--lstag", default="foldA"); ap.add_argument("--lsctr", type=float, default=1.0); ap.add_argument("--lscert", type=float, default=0.3); ap.add_argument("--lsdiv", type=float, default=0.0); ap.add_argument("--lslab", type=float, default=0.0); ap.add_argument("--lssrc", action="store_true"); ap.add_argument("--lsfdiv", type=float, default=0.0); ap.add_argument("--ema", type=float, default=0.0); ap.add_argument("--nfr", type=int, default=1); ap.add_argument("--eqv", type=float, default=0.0); ap.add_argument("--gest", type=float, default=0.0); ap.add_argument("--same", action="store_true"); ap.add_argument("--adv", type=float, default=0.0); ap.add_argument("--sel", type=float, default=0.0); ap.add_argument("--weave", type=float, default=0.0); ap.add_argument("--nlet", type=int, default=0); ap.add_argument("--place", default="oracle"); ap.add_argument("--lab", default="trace"); a = ap.parse_args()
if a.smoke: a.steps = 2
arm = f"{a.loss}{'_null' if a.null else ''}_s{a.seed}{a.tag}" + (f"_p{a.place}" if a.place != "oracle" else "") + (f"_l{a.lab}" if a.lab != "trace" else "") + (f"_n{a.nlet if a.nlet > 0 else 'all'}" if a.nlet else ""); od = f"{A2}/{arm}" + ("_smoke" if a.smoke else ""); import os; os.makedirs(od, exist_ok=True)
CK = (10, 25, 50, 100) if not a.smoke else (1, 2)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); trng = torch.Generator(device="cuda"); trng.manual_seed(1000 + a.seed)
ct, ink, sup, canon, pub = load_data(); SL = slice(0, HALF) if a.side == "left" else slice(HALF, 2 * HALF)   # --side right: adapt on the right half instead (swapped-halves check)
ct = ct[:, SL].copy(); ink, sup = ink[:, SL], sup[:, SL]
if a.nlet:
    ch = canon[:, SL]; ink = ch > 0.5; conf = (ch > 0.5) | (ch < 0.2); B = 416; nonempty = np.asarray(ct).max(-1) > 0
    if a.nlet < 0: sup = conf & nonempty
    else:
        r_ = np.random.default_rng(100 + a.seed); ii = np.cumsum(np.cumsum(ink.astype(np.float32), 0), 1); box = lambda y, x: (ii[y + B - 1, x + B - 1] - (ii[y - 1, x + B - 1] if y else 0) - (ii[y + B - 1, x - 1] if x else 0) + (ii[y - 1, x - 1] if y and x else 0)) / B ** 2
        cands = [(y, x) for y in range(0, 3072 - B, 52) for x in range(0, HALF - B, 52) if 0.15 <= box(y, x) <= 0.6 and nonempty[y:y + B:8, x:x + B:8].mean() > 0.98]; r_.shuffle(cands); chosen = []
        for y, x in cands:
            if all(abs(y - yy) >= B or abs(x - xx) >= B for yy, xx in chosen): chosen.append((y, x))
            if len(chosen) == a.nlet: break
        sup = np.zeros_like(ink); [sup.__setitem__((slice(y, y + B), slice(x, x + B)), conf[y:y + B, x:x + B]) for y, x in chosen]; print("simulated labels:", len(chosen), "boxes at", chosen, "labelled share of the half %.4f" % sup.mean(), flush=True)
if a.labfile:   # precomputed labels for the whole region (uint8: 0 unlabelled, 1 background, 2 ink), e.g. the pixels a handwriting model traced; use with --loss oracle
    lab_ = np.load(a.labfile)[:, SL]; ink = lab_ == 2; sup = lab_ > 0; print("labels from", a.labfile, "| labelled share of the half %.4f, ink share of labels %.3f" % (sup.mean(), ink[sup].mean()), flush=True)
if a.null: ct, ink, sup = shuf64(ct), shuf64(ink), shuf64(sup)
v = to_vol(ct); model, tp = load_model(); train_p = [p for _, p in tp]; print("trainable", sum(p.numel() for p in train_p), flush=True)
# source (step-0) map of ADAPT, computed once with the source weights (same for null arm on its own shuffled input)
Psrc, Zsrc = full_map(model, v, True); Psrc_t = torch.from_numpy(Psrc).cuda()
if a.nlet and (a.place != "oracle" or a.lab != "trace"):
    # where-to-look batch (2026-11-19). --place score: boxes chosen from the starting map alone by the handwriting scorer (wtl_lib.pick_boxes);
    # --place rand: boxes anywhere on non-empty CT. --lab confirm: the person only says yes/no to what the starting map already shows, so labels
    # exist only where the starting map is above 0.5 (true strokes confirmed, false ones rejected; nothing about ink the map missed).
    import wtl_lib as WL
    if a.nlet > 0:
        if a.place != "oracle":
            fn = None
            if a.place == "score": sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); import holdout as Ho; fn = Ho.idea5_fn("idea5_linear"); torch.manual_seed(a.seed)
            chosen, vals = WL.pick_boxes(Psrc, nonempty, a.nlet, a.place, a.seed, fn); del fn
        bm = np.zeros(ink.shape, bool); [bm.__setitem__((slice(y, y + B), slice(x, x + B)), True) for y, x in chosen]
    else: bm = nonempty
    sup = bm & conf & ((Psrc > 0.5) if a.lab == "confirm" else True)
    print(f"placement {a.place}, labels {a.lab}:", (len(chosen), chosen) if a.nlet > 0 else "whole half", "| labelled share of the half %.4f, ink share of labels %.3f, true-ink share inside boxes %.3f" % (sup.mean(), ink[sup].mean() if sup.any() else 0, ink[bm].mean()), flush=True)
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
if a.adv > 0:
    import bench
    _Sw, _yw = bench.windows(); _rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json")); WW = torch.tensor([r["weight"] for r in _rows], device=dev).float(); SWt = torch.from_numpy(_Sw).to(dev); YWt = torch.from_numpy(_yw).float().to(dev); TXT = torch.nonzero(YWt > 0.5)[:, 0]
    _hp = [p_ for m_ in I5E.models for p_ in m_.h.parameters()]; [p_.requires_grad_(True) for p_ in _hp]; hopt = torch.optim.Adam(_hp, lr=a.adv); FAKE = []; trng2 = torch.Generator(device="cuda"); trng2.manual_seed(7000 + a.seed)
    def d_step(Pa_det):
        FAKE.append(I5E.prep(Pa_det).detach()); del FAKE[:-16]; fk = torch.cat(FAKE); B = fk.shape[0]
        i = torch.randint(0, len(SWt), (32,), device=dev, generator=trng2); j = TXT[torch.randint(0, len(TXT), (B,), device=dev, generator=trng2)]
        x = torch.cat([affine(SWt[i][:, None], **rand_aff(32, smin=0.85, smax=1.0, shift=0.08, g=trng2)), affine(SWt[j][:, None], **rand_aff(B, smin=0.85, smax=1.0, shift=0.08, g=trng2)), fk]); ld = 0; gap = 0
        for m_ in I5E.models:
            with torch.no_grad(): f_ = m_.m((x.repeat(1, 3, 1, 1) - 0.45) / 0.25)
            s_ = m_.h(f_)[:, 0]; gap += float((s_[32:32 + B].mean() - s_[32 + B:].mean()).detach())
            ld = ld + (F.binary_cross_entropy_with_logits(s_[:32], YWt[i], reduction="none") * WW[i]).mean() + F.softplus(-s_[32:32 + B]).mean() + F.softplus(s_[32 + B:]).mean()
        hopt.zero_grad(); ld.backward(); hopt.step(); return float(ld.detach()) / len(I5E.models), gap / len(I5E.models)
if a.gest > 0:
    # gestalt scorer (code/scoring_eval/hw/gestalt): same frozen letter backbones, heads trained on 1.5-2.2 cm frames; input rank-normalised at 384 px, halved to 192 px
    FS = 1536
    class GST(nn.Module):
        def __init__(s_, f, ck):
            super().__init__(); m = torchvision.models.resnet18(weights=None); c = torch.load(HW.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
            m.fc = nn.Identity(); s_.m = m; s_.h = nn.Linear(512, 1); s_.h.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/gestalt/gestalt_letter_head{f}.pt", map_location="cpu"))
        def forward(s_, x): return s_.h(s_.m((F.avg_pool2d(x, 2).repeat(1, 3, 1, 1) - 0.45) / 0.25))
    GE = Ens("D2", [GST(f, ck).to(dev) for f, ck in enumerate(HW.LETTER)], size=384); torch.manual_seed(a.seed)
    def frame_logits_n(model, v, fy, fx, ph, n):
        y0 = fy + 128 - int(ph[0]); x0 = fx + 128 - int(ph[1]); k = n // 128 + 1; reg = v[:, y0:y0 + k * 128, x0:x0 + k * 128]; pos = [(y, x) for y in range(0, k * 128, 128) for x in range(0, k * 128, 128)]
        return fwd(model, reg, pos).view(k, k, 128, 128).permute(0, 2, 1, 3).reshape(k * 128, k * 128)[int(ph[0]):int(ph[0]) + n, int(ph[1]):int(ph[1]) + n]
    SD5 = SDG = 0.6   # spread of either scorer over frames of one map (gest_units.py: 0.55-0.7 for Idea 5, 0.5-0.65 for gestalt, on both regions): the unit in which improvement is compared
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
model0 = load_model(train=False)[0] if (a.same or a.gest > 0) else None
if a.weave > 0:
    import weave_copy as WC
    WVt = torch.from_numpy(WC.weave_images(ct, sub=1).astype(np.float16)).cuda()      # [12, H, W] of the (possibly shuffled) half the adaptation trains on
    def weave_term(P, Ps, fy, fx):
        n = P.shape[-1]; f = F.avg_pool2d(WVt[:, fy:fy + n, fx:fx + n][None].float(), 4)[0]; f = (f - f.mean((1, 2), keepdim=True)) / (f.std((1, 2), keepdim=True) + 1e-6)
        def corr(x): x = F.avg_pool2d(x[None, None], 4)[0, 0]; x = (x - x.mean()) / (x.std() + 1e-6); return (f * x[None]).mean((1, 2))
        c = corr(P); c0 = corr(Ps).abs().clamp(min=0.10).detach()        # allowed: what the starting map already had on this frame, at least 0.10
        return 30 * F.relu(c.abs() - c0).pow(2).sum(), float(c.abs().max().detach())
if a.sel > 0:
    with torch.no_grad(): _g = torch.cat([I5E.value(torch.stack([Psrc_t[y:y + 1024, x:x + 1024] for x in range(0, HALF - 1023, 128)])) for y in range(0, 2049, 128)])
    SEL_T = float(torch.quantile(_g, 1 - a.sel)); print("frame selection: starting-map Idea 5 over %d frames: min %.2f median %.2f max %.2f; training on frames above %.2f" % (len(_g), float(_g.min()), float(_g.median()), float(_g.max()), SEL_T), flush=True)
if a.loss == "ls" or a.anchlet > 0:
    sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/letters_truth"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/greek_htr")
    import letterseg as LSM, pages as PG, pickle
    LSN = LSM.load(a.lstag); [p_.requires_grad_(False) for p_ in LSN.parameters()]; torch.manual_seed(a.seed)
    from greek_lm import LM; _lm = pickle.load(open(f"{R}/data/greek_htr/greek_lm5.pkl", "rb")); LS_PRIOR = torch.tensor([_lm.prob("", c_) for c_ in LSM.LET], device="cuda"); LS_PRIOR = LS_PRIOR / LS_PRIOR.sum(); LS_MIX = [LS_PRIOR.clone()]; LS_FS = [None]
    def ls_terms(P):
        """P [1024,1024] with grad -> (centre strength, naming entropy, letter mix [24], traced ink [1024,1024] detached)"""
        zi, zc, zh = LSN(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); pc = F.softmax(zc.float(), 1)[0]; ln_ = 1 - pc[24]; q = pc[:24] / ln_.clamp(min=1e-4)
        h_ = torch.sigmoid(zh.float())[0, 0]; ctr = h_.flatten().topk(40).values.mean(); ent = (-(q * torch.log(q + 1e-6)).sum(0) * ln_.detach()).sum() / ln_.detach().sum().clamp(min=1e-4)
        pk_ = (h_ == F.max_pool2d(h_[None, None], 5, 1, 2)[0, 0]) & (h_ > 0.15); ys_, xs_ = torch.nonzero(pk_, as_tuple=True); o_ = torch.argsort(h_[ys_, xs_], descending=True)[:16]; fs_ = h_.sum() * 0
        if len(o_) >= 3: f_ = F.normalize(F.avg_pool2d(LSN.last_d2.float(), 5, 1, 2)[0][:, ys_[o_], xs_[o_]].t(), dim=1); sm_ = f_ @ f_.t(); fs_ = (sm_.sum() - sm_.diag().sum()) / (len(o_) * (len(o_) - 1))
        LS_FS[0] = fs_
        return ctr, ent, pc[:24].sum((1, 2)) / ln_.sum().clamp(min=1e-4), F.interpolate(torch.sigmoid(zi.float()).detach(), size=1024, mode="bilinear", align_corners=False)[0, 0]
if a.anch > 0 or a.anchlet > 0:
    _C = f"{R}/outputs/scoring_eval/L3/cache"; _lab = np.load(f"{_C}/lab.npy", mmap_mode="r"); _ctm = np.load(f"{_C}/ct.npy", mmap_mode="r")
    _sh = np.array([float((np.asarray(_lab[i][::4, ::4]) > 0).mean()) for i in range(len(_lab))]); _ok = np.nonzero(_sh > 0.05)[0]; _ids = np.sort(np.random.default_rng(900).permutation(_ok)[:a.anchn])   # same tiles for every seed; anch_eval.py tests on the tiles after these
    ACT = torch.from_numpy(np.stack([np.asarray(_ctm[i]) for i in _ids])).cuda(); ALAB = torch.from_numpy(np.stack([np.asarray(_lab[i]) for i in _ids])).cuda(); _lb = (ALAB > 0).cpu().numpy()
    acand = np.array([(t, y, x) for t in range(len(_ids)) for y in range(0, 385, 64) for x in range(0, 385, 64) if _lb[t, y:y + 128, x:x + 128].sum() >= 600]); rng3 = np.random.default_rng(9000 + a.seed); FWDt = torch.tensor(FWD, device="cuda")
    print("anchor: %d labelled tiles of the other scrolls (of %d with labels on over 5%% of the tile), %d crops" % (len(_ids), len(_ok), len(acand)), flush=True)
    def anch_ink():
        sel = acand[rng3.integers(0, len(acand), 32)]; xs, ys = [], []
        for t, y, x in sel:
            c = ACT[t, y:y + 128, x:x + 128].index_select(2, FWDt).permute(2, 0, 1); l = ALAB[t, y:y + 128, x:x + 128]; k = int(rng3.integers(0, 4)); fl = bool(rng3.integers(0, 2))
            c = torch.rot90(c, k, (1, 2)); l = torch.rot90(l, k, (0, 1))
            if fl: c = c.flip(2); l = l.flip(1)
            xs.append(c); ys.append(l)
        with torch.autocast("cuda", dtype=torch.bfloat16): z_ = model(teacher_model.robust_mad(torch.stack(xs).float()[:, None]))
        return l3_train.loss_fn(z_, torch.stack(ys))
    _p16 = [(y, x) for y in range(0, 512, 128) for x in range(0, 512, 128)]
    def tile_map(mdl, t): return fwd(mdl, ACT[t].index_select(2, FWDt).permute(2, 0, 1), _p16).view(4, 4, 128, 128).permute(0, 2, 1, 3).reshape(512, 512).sigmoid()   # [512,512] map of anchor tile t
    def anch_let(nt=4):
        ts = rng3.integers(0, len(_ids), nt); P_ = torch.stack([tile_map(model, int(t)) for t in ts]); L_ = ALAB[torch.from_numpy(ts).cuda()]
        ink_ = F.adaptive_avg_pool2d((L_ == 2).float()[:, None], 96); sup_ = (F.adaptive_avg_pool2d((L_ > 0).float()[:, None], 96) > 0.5).float(); s24 = (F.adaptive_avg_pool2d(sup_, 24) > 0.5).float()
        zi, zc, zh = LSN(PG.soft_rank(F.adaptive_avg_pool2d(P_[:, None], 96)).view(nt, 1, 96, 96))
        with torch.no_grad(): ti, tc, th = LSN(ink_)      # what the letter model reads from the clean hand label
        l_i = (F.binary_cross_entropy_with_logits(zi.float(), (ink_ > 0.5).float(), reduction="none") * sup_).sum() / sup_.sum().clamp(min=1)
        pt = F.softmax(tc.float(), 1); l_c = ((pt * (torch.log(pt + 1e-6) - F.log_softmax(zc.float(), 1))).sum(1, keepdim=True) * s24).sum() / s24.sum().clamp(min=1)
        l_h = (F.binary_cross_entropy_with_logits(zh.float(), torch.sigmoid(th.float()), reduction="none") * s24).sum() / s24.sum().clamp(min=1)
        return l_i + l_c + l_h, (float(l_i.detach()), float(l_c.detach()), float(l_h.detach()))
opt = torch.optim.Adam(train_p, lr=a.lr); ANCH_LOG = []; log = []; t0 = time.time(); skipped = 0; rng2 = np.random.default_rng(5000 + a.seed)
ema = {n_: p.detach().clone() for n_, p in tp} if a.ema > 0 else None
if ema is not None: os.makedirs(od.replace(arm, arm + "_ema"), exist_ok=True)
def penalty(P, Pmean_src): return 10 * F.relu((P.mean() - Pmean_src).abs() - 0.05) ** 2
def cons_term(P, Ps, sig=20.0):
    """Coarse agreement (--cons): at a scale of about a third of a letter the adapted map must keep its ink where the starting map had it.
    Both frames are reduced to 192 px, their difference is low-passed (sigma 20 px, about 1 mm) and its mean square is divided by the
    variance of the low-passed starting map. Detail inside that envelope (stroke shape) is free; new ink in empty areas is not."""
    n = round(192 * P.shape[-1] / 1024); d = F.adaptive_avg_pool2d(P[None, None], n) - F.adaptive_avg_pool2d(Ps[None, None], n); b = F.adaptive_avg_pool2d(Ps[None, None], n)   # 52.5 um per pixel at any frame size
    return lowpass(d, sig).pow(2).mean() / lowpass(b - b.mean(), sig).pow(2).mean().clamp(min=1e-6)
GATE_T = None
if a.lsgate > 0:   # label-free frame gate: train only on frames whose STARTING map has a high share of pixels above 0.5 (dense writing)
    _ne = torch.from_numpy(np.asarray(ct).max(-1) > 0).cuda(); _dens = lambda y_, x_: float((Psrc_t[y_:y_ + 1024, x_:x_ + 1024] > 0.5).float().mean())
    _g = torch.tensor([_dens(y_, x_) for y_ in range(0, 2049, 64) for x_ in range(0, HALF - 1023, 64) if float(_ne[y_:y_ + 1024, x_:x_ + 1024].float().mean()) >= 0.9])
    GATE_T = float(torch.quantile(_g, 1 - a.lsgate)); print("density gate: starting-map share > 0.5 over %d frames: median %.3f; training on frames above %.3f (top %.0f%%)" % (len(_g), float(_g.median()), GATE_T, 100 * a.lsgate), flush=True)
for step in range(1, a.steps + 1):
  opt.zero_grad(); tot = 0.0
  for _f in range(a.nfr):
    fy, fx, ph = frame_plan(rng)                      # same frame sequence in every arm (same seed)
    if GATE_T is not None:
        while _dens(fy, fx) < GATE_T: fy, fx, ph = frame_plan(rng)
    if a.sel > 0:
        with torch.no_grad():
            while float(I5E.value(Psrc_t[None, fy:fy + 1024, fx:fx + 1024])[0]) < SEL_T: fy, fx, ph = frame_plan(rng)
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
        if a.gest > 0:
            fy = int(rng2.integers(0, 3072 - FS + 1)); fx = 0; z = frame_logits_n(model, v, fy, fx, ph, FS); P = z.sigmoid(); Ps = Psrc_t[fy:fy + FS, fx:fx + FS]
            cr = [(int(rng2.integers(0, FS - 1023)), int(rng2.integers(0, FS - 1023))) for _ in range(2)]; g = rand_aff(2, smin=0.85, smax=1.0, shift=0.08, g=trng)
            Pa = affine(torch.stack([P[y:y + 1024, x:x + 1024] for y, x in cr])[:, None], **g)[:, 0]
            with torch.no_grad(): P0f = frame_logits_n(model0, v, fy, fx, ph, FS).sigmoid(); b5 = I5E.value(affine(torch.stack([P0f[y:y + 1024, x:x + 1024] for y, x in cr])[:, None], **g)[:, 0]).mean(); bg = GE.value(P0f[None])[0]   # starting model, same tiling, crops and random turn
            d5 = (I5E.value(Pa).mean() - b5) / SD5; dg = (GE.value(P[None])[0] - bg) / SDG            # improvement over the starting map, in units of each scorer's spread
            ct_ = cons_term(P, P0f if a.same else Ps) if a.cons > 0 else P.sum() * 0; pn_ = penalty(P, Ps.mean()); loss = a.gest * torch.logsumexp(torch.stack([-d5, -dg]) / a.gest, 0) + pn_ + a.cons * ct_
            if step <= 3 or step % 10 == 0: print('  d5 %+.2f dg %+.2f cons %.3f pen %.3f' % (float(d5.detach()), float(dg.detach()), float(ct_.detach()), float(pn_.detach())), flush=True)
        else:
            if a.lsarr > 0:   # keep the 81 tile outputs so the same frame can be reassembled with its tiles shuffled
                _y0 = fy + 128 - int(ph[0]); _x0 = fx + 128 - int(ph[1]); ZT = fwd(model, v[:, _y0:_y0 + 1152, _x0:_x0 + 1152], [(y_, x_) for y_ in range(0, 1152, 128) for x_ in range(0, 1152, 128)])
                asm_ = lambda zt_: zt_.view(9, 9, 128, 128).permute(0, 2, 1, 3).reshape(1152, 1152)[int(ph[0]):int(ph[0]) + 1024, int(ph[1]):int(ph[1]) + 1024]; z = asm_(ZT)
            else: z = frame_logits(model, v, fy, fx, ph, rot, flip)
            P = z.sigmoid(); Ps = Psrc_t[fy:fy + 1024, fx:fx + 1024]; Pc = Ps
            if a.same:
                with torch.no_grad(): Pc = frame_logits(model0, v, fy, fx, ph, rot, flip).sigmoid()
        if a.gest > 0: pass
        elif a.loss in ("d3", "d2raw", "i5"):
            g = rand_aff(1, smin=0.85, smax=1.0, shift=0.08, g=trng); Pa = affine(P[None, None], **g)[:, 0]
            ens = L if a.loss == "d3" else (I5E if a.loss == "i5" else D2)
            bad = invalid_frames(F.adaptive_avg_pool2d(Pa[None], 192)[0])[0] if a.loss in ("d3", "i5") else torch.zeros((), dtype=torch.bool)
            if bool(bad): skipped += 1; loss = (P.mean() * 0)
            Pa_last = None if bool(bad) else Pa.detach()
            if bool(bad): pass
            else: loss = -ens.value(Pa)[0] + (penalty(P, Ps.mean()) if a.loss in ("d3", "i5") else 0) + (a.cons * cons_term(P, Pc) if a.cons > 0 else 0)
        elif a.loss == "ent": loss = -(P * torch.log(P + 1e-6) + (1 - P) * torch.log(1 - P + 1e-6)).mean() + 10 * (P.mean() - Ps.mean()) ** 2
        elif a.loss == "pl":
            q = torch.quantile(Ps.flatten()[::7], torch.tensor([0.60, 0.88], device="cuda")); yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda"); yl[Ps <= q[0]] = 1; yl[Ps >= q[1]] = 2
            loss = l3_train.loss_fn(z[None, None], yl[None])
        elif a.loss in ("pplf", "pplp"):
            c = clean_map(Ps); q = torch.quantile(Ps.flatten()[::7], torch.tensor([0.60, 0.88], device="cuda")); yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda")
            if a.loss == "pplf": yl[Ps <= q[0]] = 1; yl[(Ps >= q[1]) & (c >= 0.5)] = 2; yl[(Ps >= q[1]) & (c < 0.15)] = 1
            else: yl[c <= 0.1] = 1; yl[c >= 0.6] = 2
            loss = l3_train.loss_fn(z[None, None], yl[None]); log_extra = dict(ink_frac=float((yl == 2).float().mean()), bg_frac=float((yl == 1).float().mean()))
        elif a.loss == "ls":
            arr_ = P.sum() * 0
            if a.lsarr > 0: arr_ = torch.stack([ls_terms(asm_(ZT[torch.randperm(81, generator=trng, device="cuda")]).sigmoid())[0] for _ in range(a.lsarrn)]).mean()
            ctr_, ent_, mix_, tr_ = ls_terms(P); mm_ = 0.8 * LS_MIX[0] + 0.2 * mix_; kl_ = (mm_ * (torch.log(mm_ + 1e-6) - torch.log(LS_PRIOR))).sum(); LS_MIX[0] = mm_.detach()
            loss = -a.lsctr * ctr_ + a.lscert * ent_ + a.lsdiv * kl_ + a.lsfdiv * LS_FS[0] + penalty(P, Ps.mean())
            if a.lsarr > 0:
                loss = loss + a.lsarr * (arr_ - ctr_)
                if step <= 3 or step % 10 == 0: print('  arrangement: centre strength as is %.3f, tiles shuffled %.3f, contrast %+.3f' % (float(ctr_.detach()), float(arr_.detach()), float((ctr_ - arr_).detach())), flush=True)
            if a.lslab > 0:
                if a.lssrc:
                    with torch.no_grad(): tr_ = ls_terms(Ps)[3]
                yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda"); yl[tr_ <= 0.1] = 1; yl[tr_ >= 0.6] = 2; yl[(yl == 2) & (P.detach() < a.lsand)] = 0; loss = loss + a.lslab * l3_train.loss_fn(z[None, None], yl[None])
            if step <= 3 or step % 10 == 0: top_ = torch.topk(LS_MIX[0], 5); print('  letters: centre strength %.3f, naming entropy %.2f, mix vs Greek KL %.3f, shape similarity %.3f, most read %s' % (float(ctr_.detach()), float(ent_.detach()), float(kl_.detach()), float(LS_FS[0].detach()), ' '.join(f"{LSM.LET[i]}{float(v_):.2f}" for v_, i in zip(top_.values, top_.indices))), flush=True)
        elif a.loss == "spec": loss = penalty(P, Ps.mean())
        if a.spec > 0: loss = loss + a.spec * RT.spec_term(P)
        if a.eqv > 0:
            while True:
                r2, f2 = int(rng2.integers(0, 4)), bool(rng2.integers(0, 2))
                if (r2, f2) != (rot, flip): break
            P2 = frame_logits(model, v, fy, fx, ph, r2, f2).sigmoid(); loss = loss + a.eqv * (P - P2).pow(2).mean() / Ps.var().clamp(min=1e-4)
        if a.weave > 0:
            wt_, wmax_ = weave_term(P, Ps, fy, fx); loss = loss + a.weave * wt_
            if step <= 3 or step % 10 == 0: print('  weave: largest |corr| %.3f, penalty %.3f' % (wmax_, float(wt_.detach())), flush=True)
        if a.tv > 0: loss = loss + a.tv * RT.tv_term(P, Ps)
        if a.fib > 0: loss = loss + a.fib * RT.fib_term(P, Ps)
        if a.cons > 0 and a.loss != "i5": loss = loss + a.cons * cons_term(P, Pc)
        if a.i5w > 0 and a.loss != "i5":
            g_ = rand_aff(1, smin=0.85, smax=1.0, shift=0.08, g=trng); loss = loss + a.i5w * (-I5E.value(affine(P[None, None], **g_)[:, 0])[0])
    if a.anch > 0 or a.anchlet > 0:
        tg_ = float(loss.detach()); ai_ = anch_ink() if a.anch > 0 else None; al_ = anch_let() if a.anchlet > 0 else None
        if a.anchbal == 0 and (step <= 3 or step % 10 == 0):   # do the target gradient and the anchor gradient pull the shared weights in conflicting directions (cosine < 0) or unrelated ones (about 0)?
            gv_ = lambda l_: torch.cat([(g_ if g_ is not None else torch.zeros_like(p_)).flatten() for g_, p_ in zip(torch.autograd.grad(l_, train_p, retain_graph=True, allow_unused=True), train_p)]).float()
            gt_ = gv_(loss); ga_ = gv_((a.anch * ai_ if ai_ is not None else 0) + (a.anchlet * al_[0] if al_ is not None else 0)); cs_ = float(F.cosine_similarity(gt_, ga_, 0)); ANCH_LOG.append(dict(step=step, g_target=float(gt_.norm()), g_anchor=float(ga_.norm()), cos=cs_))
            print('  gradient size: target %.2f, anchor %.2f, cosine between them %+.3f' % (float(gt_.norm()), float(ga_.norm()), cs_), flush=True)
        if a.anchbal > 0:
            gv2_ = lambda l_: [(g_ if g_ is not None else torch.zeros_like(p_)).float() for g_, p_ in zip(torch.autograd.grad(l_, train_p, retain_graph=False, allow_unused=True), train_p)]
            gT_ = gv2_(loss); gA_ = gv2_((a.anch * ai_ if ai_ is not None else 0) + (a.anchlet * al_[0] if al_ is not None else 0)); nT_ = torch.sqrt(sum((g_ ** 2).sum() for g_ in gT_)) + 1e-12; nA_ = torch.sqrt(sum((g_ ** 2).sum() for g_ in gA_)) + 1e-12
            gT_ = [g_ / nT_ for g_ in gT_]; gA_ = [g_ / nA_ for g_ in gA_]; dot_ = sum((x_ * y_).sum() for x_, y_ in zip(gT_, gA_))
            if a.anchproj and float(dot_) < 0: gT_ = [x_ - dot_ * y_ for x_, y_ in zip(gT_, gA_)]
            for p_, x_, y_ in zip(train_p, gT_, gA_): p_.grad = (x_ + a.anchbal * y_ if p_.grad is None else p_.grad + x_ + a.anchbal * y_) / a.nfr
            if step <= 3 or step % 10 == 0: print('  balanced: target gradient %.2f, anchor gradient %.2f before scaling, cosine %+.3f' % (float(nT_), float(nA_), float(dot_)), flush=True)
            tot += float(loss.detach()) / a.nfr; continue
        if ai_ is not None: loss = loss + a.anch * ai_
        if al_ is not None: loss = loss + a.anchlet * al_[0]
        if step <= 3 or step % 10 == 0: print('  anchor: target term %+.3f, ink loss on the other scrolls %s, letter reading there (traced ink / letter named / centre) %s' % (tg_, 'off' if ai_ is None else '%.3f' % float(ai_.detach()), 'off' if al_ is None else '%.3f / %.3f / %.3f' % al_[1]), flush=True)
    (loss / a.nfr).backward(); tot += float(loss.detach()) / a.nfr
  gn = float(torch.nn.utils.clip_grad_norm_(train_p, 1.0)); opt.step()
  if a.adv > 0 and Pa_last is not None:
    ld_, gap_ = d_step(Pa_last)
    if step <= 3 or step % 10 == 0: print('  heads: loss %.3f, real text minus model frames %+.2f' % (ld_, gap_), flush=True)
  if ema is not None:
    for n_, p_ in tp: ema[n_].mul_(a.ema).add_(p_.detach(), alpha=1 - a.ema)
  log.append(dict(step=step, loss=tot, gnorm=gn, meanP=float(torch.sigmoid(z).mean()) if a.loss != "oracle" else None))
  if step % 5 == 0 or step < 3: print(step, f"loss {tot:+.3f} gnorm {gn:.3f} {time.time()-t0:.0f}s", flush=True)
  if step in CK:
    torch.save({n_: p.detach().cpu() for n_, p in tp}, f"{od}/step{step:03d}.pt")
    if ema is not None: torch.save({n_: e_.cpu() for n_, e_ in ema.items()}, f"{od.replace(arm, arm + '_ema')}/step{step:03d}.pt")
if a.adv > 0: torch.save([m_.h.state_dict() for m_ in I5E.models], f"{od}/adv_heads.pt")
json.dump(dict(arm=arm, args=vars(a), skipped_invalid=skipped, log=log, anch_log=ANCH_LOG, peak_gb=torch.cuda.max_memory_allocated() / 2**30, secs=time.time() - t0), open(f"{od}/train.json", "w"), indent=1)
print("peak GB", torch.cuda.max_memory_allocated() / 2**30, "skipped", skipped)
