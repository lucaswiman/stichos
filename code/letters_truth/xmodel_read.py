"""Cross-model letter reading (2026-11-20). Does LetterSeg name the same Greek letter at the same place on maps from different ink models?
Two ink models that do not share training data can only agree on a letter's identity beyond chance if the letter's shape is in the CT.
Calibration on Scroll 1 (161 verified letters, regions r1 r2 r3 r4 r6 r7): maps = standard (labels' model), weak, argus-v3 / tequila /
ink9um run by us on 128 px tiles (all three were trained on Scroll 1, so they are near-label quality there). For each true letter the
strongest argus-map centre peak inside its box (box centre if none) is read on every map (LetterSeg class map in a +-96 px window,
weighted by its ink output; the fold whose training noise excluded that region). Accuracy per map, pairwise agreement, share right when
two maps agree, chance agreement (pairs shuffled).
Orientation test: the reading criteria on the 8 turned / mirrored views of the Scroll 1 maps (truth is upright) -> which criterion finds upright.
Unread segments: the same reading at the centre peaks of the published argus map (both folds averaged), in the view chosen by that criterion.
usage: xmodel_read.py s1maps | s1 | orient | unread   -> outputs/letters_truth/xmodel_*.json / .md"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/letters_truth"
for p in ("code/scorer_loss", "code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import a2_common as AC, teacher_model, letterseg as LSM, pages as PG, dense_lib as DL
LET = LSM.LET; dev = "cuda"; REGS = ["r1", "r2", "r3", "r4", "r6", "r7"]; FOLD = dict(r1=0, r2=0, r7=0, r3=1, r4=1, r6=1); S1M = f"{O}/s1maps"
CK = dict(argus=f"{R}/models/argus-v3/argus-v3.pth", tequila=f"{R}/models/tequila/production/four_scrolls_scan_transfer_seed42.pth", ink9um=f"{R}/models/ink9um/hybrid_3d2d-seed42/step-075000.pth")
SEGS = dict(pherc0211=f"{R}/data/pherc0211_lines123", pherc0343=f"{R}/data/pherc0343_w047", pherc1447=f"{R}/data/pherc1447_0702")
UMAPS = ["pub_argus", "argus128", "tequila", "ink9um", "weak", "argus128_rev"]

def build(path):
    m = teacher_model.HybridInk(); m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True)["model"].items()}); return m.cuda().eval()
def view(M, k):   # k = 0..3 quarter turns, +4 = mirrored first
    M = M[:, ::-1] if k >= 4 else M; return np.ascontiguousarray(np.rot90(M, k % 4))

@torch.no_grad()
def infer(nets, M):
    """whole-map LetterSeg (1 cm frames at stride 256, averaged over frames and nets) -> ink4 [h,w], cls [25,h,w], ctr [h,w] at 1/4 resolution."""
    H0, W0 = M.shape; H, W = max(H0, 1024), max(W0, 1024); T = torch.zeros(H, W, device=dev); T[:H0, :W0] = torch.from_numpy(np.ascontiguousarray(M, dtype=np.float32)).to(dev)
    ys = sorted(set(list(range(0, H - 1023, 256)) + [H - 1024])); xs = sorted(set(list(range(0, W - 1023, 256)) + [W - 1024])); fr = [(y, x) for y in ys for x in xs]
    h, w = H // 4, W // 4; ink = torch.zeros(h, w, device=dev); cls = torch.zeros(25, h, w, device=dev); ctr = torch.zeros(h, w, device=dev); n = torch.zeros(h, w, device=dev)
    for i in range(0, len(fr), 32):
        b = fr[i:i + 32]; X = torch.stack([F.interpolate(T[y:y + 1024, x:x + 1024][None, None], size=192, mode="area")[0] for y, x in b]); X = PG.soft_rank(X).view(len(b), 1, 192, 192)
        for net in nets:
            zi, zc, zh = net(X); zi = F.interpolate(torch.sigmoid(zi.float()), size=256, mode="bilinear", align_corners=False); zc = F.interpolate(F.softmax(zc.float(), 1), size=256, mode="bilinear", align_corners=False); zh = F.interpolate(torch.sigmoid(zh.float()), size=256, mode="bilinear", align_corners=False)
            for j, (y, x) in enumerate(b):
                sl = (slice(y // 4, y // 4 + 256), slice(x // 4, x // 4 + 256)); ink[sl] += zi[j, 0]; cls[(slice(None),) + sl] += zc[j]; ctr[sl] += zh[j, 0]; n[sl] += 1
    n = n.clamp(min=1); return (ink / n)[:H0 // 4, :W0 // 4], (cls / n)[:, :H0 // 4, :W0 // 4], (ctr / n)[:H0 // 4, :W0 // 4]
NMS = int(os.environ.get("NMS", "111"))   # peak suppression window in 1/4-res cells (111 = peaks >= 222 px apart, the Scroll 1 setting; 71 = 142 px)
def peaks(ctr, ok=None, thr=0.02):
    pk = (ctr == F.max_pool2d(ctr[None, None], NMS, 1, NMS // 2)[0, 0]) & (ctr > thr)
    if ok is not None: pk &= ok
    ys, xs = torch.nonzero(pk, as_tuple=True); o = torch.argsort(ctr[ys, xs], descending=True); return [(int(ys[i]), int(xs[i]), float(ctr[ys[i], xs[i]])) for i in o.tolist()]
def read_at(out, pts):
    """class probabilities [n,24] at points (cell coords): LetterSeg class map in a +-24 cell window weighted by its ink output"""
    ink, cls, ctr = out; res = []
    for cy, cx in pts:
        a, b, c, d = max(cy - 24, 0), cy + 25, max(cx - 24, 0), cx + 25; sc = (cls[:24, a:b, c:d] * ink[a:b, c:d]).sum((1, 2)); res.append((sc / sc.sum().clamp(min=1e-9)).cpu().numpy())
    return np.array(res).reshape(-1, 24)
def chance(a, b, rng, n=500): return float(np.mean([(a == b[rng.permutation(len(b))]).mean() for _ in range(n)])) if len(a) else float("nan")
def kappa(a, b, rng, nb=300):
    """chance-corrected agreement (Cohen's kappa with the shuffled-pairs chance) and a bootstrap 90% interval over letters"""
    def k(i): ag = (a[i] == b[i]).mean(); ch = chance(a[i], b[i], rng, 50); return (ag - ch) / max(1 - ch, 1e-6)
    if len(a) < 3: return float("nan"), (float("nan"), float("nan"))
    ks = [k(rng.integers(0, len(a), len(a))) for _ in range(nb)]; return float(k(np.arange(len(a)))), (float(np.quantile(ks, 0.05)), float(np.quantile(ks, 0.95)))
def ensure_s1maps():
    os.makedirs(S1M, exist_ok=True)
    for nm, path in CK.items():
        if all(os.path.exists(f"{S1M}/{nm}_{r}.npy") for r in REGS): continue
        m = build(path)
        for r in REGS:
            if os.path.exists(f"{S1M}/{nm}_{r}.npy"): continue
            ct = np.load(f"{DL.pilot(r)}/s1_ds4_16pl.npy"); ne = ct.max(-1) > 0; M = AC.full_map(m, AC.to_vol(ct)).astype(np.float32); M[~ne] = 0; np.save(f"{S1M}/{nm}_{r}.npy", M.astype(np.float16)); print("map", nm, r, flush=True)
        del m
def s1_maps(r): return {"standard": DL.canon(r), "weak": np.load(f"{R}/outputs/scorer_loss/wtl/P0_{r}.npy").astype(np.float32), **{nm: np.load(f"{S1M}/{nm}_{r}.npy").astype(np.float32) for nm in CK}}

if sys.argv[1] == "s1maps": ensure_s1maps()
if sys.argv[1] == "s1":
    nets = [LSM.load(t) for t in ("foldA", "foldB")]; T = [t for t in json.load(open(f"{O}/truth.json")) if t["ed_status"] in ("r", "u")]; rows = []; names = None
    for r in REGS:
        maps = s1_maps(r); names = list(maps); outs = {nm: infer([nets[FOLD[r]]], M) for nm, M in maps.items()}; Tr = [t for t in T if t["reg"] == r]; ctrA = outs["argus"][2]; pts = []
        for t in Tr:
            a, b, c, d = t["y0"] // 4, t["y1"] // 4 + 1, t["x0"] // 4, t["x1"] // 4 + 1; sub = ctrA[a:b, c:d]; k = int(sub.argmax()); pts.append((a + k // sub.shape[1], c + k % sub.shape[1]) if float(sub.max()) > 0.02 else ((a + b) // 2, (c + d) // 2))
        P = {nm: read_at(outs[nm], pts) for nm in names}
        for i, t in enumerate(Tr): rows.append(dict(reg=r, truth=LET.index(t["ed"]), clear=t.get("seen") == "clear", **{nm: int(P[nm][i].argmax()) for nm in names}, **{nm + "_share": float(P[nm][i].max()) for nm in names}))
        print(r, len(Tr), {nm: sum(rw[nm] == rw["truth"] for rw in rows if rw["reg"] == r) for nm in names}, flush=True)
    rng = np.random.default_rng(0); y = np.array([rw["truth"] for rw in rows]); C = {nm: np.array([rw[nm] for rw in rows]) for nm in names}; res = dict(n=len(rows), acc={nm: float((C[nm] == y).mean()) for nm in names}, pairs={})
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ag = C[a] == C[b]; kk, ci = kappa(C[a], C[b], rng); res["pairs"][f"{a}|{b}"] = dict(agree=float(ag.mean()), chance=chance(C[a], C[b], rng), kappa=kk, kappa_ci=ci, right_if_agree=float((C[a][ag] == y[ag]).mean()) if ag.any() else None, right_if_disagree_a=float((C[a][~ag] == y[~ag]).mean()) if (~ag).any() else None)
    tri = (C["argus"] == C["tequila"]) & (C["argus"] == C["ink9um"]); res["argus_tequila_ink9um_all_agree"] = dict(share=float(tri.mean()), right=float((C["argus"][tri] == y[tri]).mean()) if tri.any() else None)
    json.dump(dict(summary=res, rows=rows), open(f"{O}/xmodel_s1.json", "w"), indent=1)
    L = [f"Scroll 1, {len(rows)} verified letters: LetterSeg's letter at the argus-map centre peak in each true box", "", "| Map | letters right |", "|---|---|"] + [f"| {nm} | {res['acc'][nm]:.2f} ({int(res['acc'][nm] * len(rows))}) |" for nm in names]
    L += ["", "| Pair | same letter | chance (pairs shuffled) | kappa (90% CI) | right when they agree | right (first map) when they disagree |", "|---|---|---|---|---|---|"] + [f"| {k} | {v['agree']:.2f} | {v['chance']:.2f} | {v['kappa']:.2f} ({v['kappa_ci'][0]:.2f} to {v['kappa_ci'][1]:.2f}) | {v['right_if_agree'] or 0:.2f} | {v['right_if_disagree_a'] or 0:.2f} |" for k, v in res["pairs"].items()]
    L += ["", f"argus, tequila and ink9um all agree on {res['argus_tequila_ink9um_all_agree']['share']:.2f} of letters; right there {res['argus_tequila_ink9um_all_agree']['right'] or 0:.2f}"]
    open(f"{O}/xmodel_s1.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
def crit(out, nets_out2=None, ok=None):
    """label-free orientation criteria on one view: mean centre strength of the 40 strongest peaks, mean naming share at them, and (if a second
    net's outputs are given) agreement of the two nets' letters at them"""
    pk = peaks(out[2], ok)[:40]; pts = [(a, b) for a, b, _ in pk]; P = read_at(out, pts); c = dict(ctr=float(np.mean([p[2] for p in pk])) if pk else 0.0, share=float(P.max(1).mean()) if len(P) else 0.0)
    if nets_out2 is not None: Q = read_at(nets_out2, pts); c["fold_agree"] = float((P.argmax(1) == Q.argmax(1)).mean()) if len(P) else 0.0
    return c
if sys.argv[1] == "orient":
    nets = [LSM.load(t) for t in ("foldA", "foldB")]; res = {}
    for r in REGS:
        for nm, M in s1_maps(r).items():
            if nm not in ("standard", "argus", "tequila", "weak"): continue
            res[f"{r}|{nm}"] = [crit(infer([nets[0]], view(M, k)), infer([nets[1]], view(M, k))) for k in range(8)]
            best = {c: int(np.argmax([v[c] for v in res[f"{r}|{nm}"]])) for c in ("ctr", "share", "fold_agree")}; print(r, nm, "best view per criterion (0 = upright):", best, flush=True)
    json.dump(res, open(f"{O}/xmodel_orient.json", "w"), indent=1)
    for c in ("ctr", "share", "fold_agree"): print(c, "picks upright in", sum(int(np.argmax([v[c] for v in vs])) == 0 for vs in res.values()), "of", len(res), "| mean rank of upright", np.mean([sorted([v[c] for v in vs], reverse=True).index(vs[0][c]) for vs in res.values()]))
if sys.argv[1] == "unread":
    nets = [LSM.load(t) for t in ("foldA", "foldB")]; crit_name = os.environ.get("ORIENT_CRIT", "share"); allres = {}; rng = np.random.default_rng(0)
    for seg, d in SEGS.items():
        maps = {nm: np.load(f"{d}/maps/{nm}.npy").astype(np.float32) for nm in UMAPS}; ne = np.load(f"{d}/ct96.npy", mmap_mode="r")[:, :, 7] > 0; cj = json.load(open(f"{d}/maps/crop.json")); y0, x0 = cj["origin"]; Hs, Ws = cj["shape"]
        nem = np.zeros((Hs, Ws), bool); sub = np.asarray(ne[y0:y0 + Hs, x0:x0 + Ws]); nem[:sub.shape[0], :sub.shape[1]] = sub
        vc = {}
        for k in range(8):
            okk = torch.from_numpy(F.avg_pool2d(torch.from_numpy(view(nem, k).astype(np.float32))[None, None], 4)[0, 0].numpy() > 0.99).to(dev)
            okk = -F.max_pool2d(-okk.float()[None, None], 49, 1, 24)[0, 0] > 0.5; A = view(maps["pub_argus"], k); vc[k] = crit(infer(nets, A), None, okk); vc[k]["ok"] = okk
        kbest = int(np.argmax([vc[k][crit_name] for k in range(8)])); ok = vc[kbest]["ok"]; print(seg, "views", {k: round(vc[k][crit_name], 3) for k in range(8)}, "-> view", kbest, flush=True)
        outs = {nm: infer(nets, view(M, kbest)) for nm, M in maps.items()}; pk = [p for p in peaks(outs["pub_argus"][2], ok) if p[2] > 0.05]; pts = [(a, b) for a, b, _ in pk]
        P = {nm: read_at(outs[nm], pts) for nm in UMAPS}; C = {nm: P[nm].argmax(1) for nm in UMAPS}; pairs = {}
        for i, a in enumerate(UMAPS):
            for b in UMAPS[i + 1:]: kk, ci = kappa(C[a], C[b], rng); pairs[f"{a}|{b}"] = dict(agree=float((C[a] == C[b]).mean()), chance=chance(C[a], C[b], rng), kappa=kk, kappa_ci=ci)
        hist = np.bincount(C["pub_argus"], minlength=24) / max(len(pts), 1)
        allres[seg] = dict(view=kbest, views={k: {c: v for c, v in vc[k].items() if c != "ok"} for k in range(8)}, n_letters=len(pts), pairs=pairs, letter_hist={LET[i]: float(hist[i]) for i in range(24)},
                           letters=[dict(y=a * 4 + 2, x=b * 4 + 2, ctr=c, **{nm: LET[int(C[nm][i])] for nm in UMAPS}, **{nm + "_share": float(P[nm][i].max()) for nm in UMAPS}) for i, (a, b, c) in enumerate(pk)])
        print(seg, len(pts), "letters |", " | ".join(f"{k} {v['agree']:.2f}/{v['chance']:.2f} kappa {v['kappa']:+.2f} ({v['kappa_ci'][0]:+.2f}..{v['kappa_ci'][1]:+.2f})" for k, v in pairs.items() if k.startswith("pub_argus") or k == "tequila|ink9um"), flush=True)
        np.save(f"{d}/maps/letters_view.npy", np.array([kbest]))
    json.dump(allres, open(f"{O}/xmodel_unread.json", "w"), indent=1, ensure_ascii=False)
    L = ["Unread segments: LetterSeg letters at the published argus map's centre peaks (peaks >= %d px apart), read on every map" % (NMS // 2 * 4 + 4), ""]
    for seg, v in allres.items():
        L += [f"### {seg}: view {v['view']}, {v['n_letters']} letters", "", "| Pair | same letter | chance | kappa (90% CI) |", "|---|---|---|---|"] + [f"| {k} | {p['agree']:.2f} | {p['chance']:.2f} | {p['kappa']:+.2f} ({p['kappa_ci'][0]:+.2f} to {p['kappa_ci'][1]:+.2f}) |" for k, p in v["pairs"].items()] + [""]
    open(f"{O}/xmodel_unread.md", "w").write("\n".join(L) + "\n")
if sys.argv[1] == "pub":
    # all unread segments with published maps (data/unread_preds/maps96: argus-v3 384 px, reader-v3 = argus's parent, ink9um128 = independent,
    # 128 px tiles): letters at argus centre peaks, read on all three; control = ink9um128 read 380 px further along the line (same segment)
    import glob; nets = [LSM.load(t) for t in ("foldA", "foldB")]; D96 = f"{R}/data/unread_preds/maps96"; rows = []; seginfo = {}
    for fa in sorted(glob.glob(f"{D96}/*_argus.npy")):
        seg = os.path.basename(fa)[:-len("_argus.npy")]; maps = {m: np.load(f"{D96}/{seg}_{m}.npy").astype(np.float32) for m in ("argus", "reader", "ink9um128")}
        if min(maps["argus"].shape) < 1024: continue
        valid = maps["argus"] > 0; best = None
        for k in range(8):
            okk = torch.from_numpy(F.avg_pool2d(torch.from_numpy(view(valid, k).astype(np.float32))[None, None], 4)[0, 0].numpy() > 0.99).to(dev); okk = -F.max_pool2d(-okk.float()[None, None], 49, 1, 24)[0, 0] > 0.5
            if not bool(okk.any()): continue
            out = infer(nets, view(maps["argus"], k)); c = crit(out, None, okk)
            if best is None or c["share"] > best[0]: best = (c["share"], k, okk, out)
        if best is None: continue
        _, k, ok, outA = best; outs = {"argus": outA, **{m: infer(nets, view(maps[m], k)) for m in ("reader", "ink9um128")}}
        pk = [p for p in peaks(outA[2], ok) if p[2] > 0.05]; okc = ok.cpu().numpy(); pts = [(a, b) for a, b, _ in pk]; sh = [(a, b + 95) for a, b in pts]
        keep = [i for i, (a, b) in enumerate(sh) if b < okc.shape[1] and okc[a, b]]
        if not pts: continue
        P = {m: read_at(outs[m], pts) for m in outs}; Ps = read_at(outs["ink9um128"], sh) if True else None
        for i, (a, b, c) in enumerate(pk):
            rows.append(dict(seg=seg, y=a * 4 + 2, x=b * 4 + 2, ctr=c, **{m: int(P[m][i].argmax()) for m in P}, argus_share=float(P["argus"][i].max()), ink9um128_shift=int(Ps[i].argmax()), shift_ok=i in keep))
        seginfo[seg] = dict(view=k, letters=len(pts)); print(seg, "view", k, len(pts), "letters", flush=True)
        del outs, outA, best
    rng = np.random.default_rng(0); segs = sorted(set(r["seg"] for r in rows))
    def pooled(a_key, b_key, sel=lambda r: True, segs_=None):
        segs_ = segs if segs_ is None else segs_; ag = ch = n = 0
        for s in segs_:
            rr = [r for r in rows if r["seg"] == s and sel(r)]
            if len(rr) < 2: continue
            a = np.array([r[a_key] for r in rr]); b = np.array([r[b_key] for r in rr]); ag += (a == b).sum(); ch += chance(a, b, rng, 100) * len(rr); n += len(rr)
        return (ag / n, ch / n, (ag / n - ch / n) / (1 - ch / n), n) if n else (np.nan, np.nan, np.nan, 0)
    def ci(a_key, b_key, sel=lambda r: True):
        ks = [pooled(a_key, b_key, sel, list(rng.choice(segs, len(segs))))[2] for _ in range(200)]; return float(np.nanquantile(ks, 0.05)), float(np.nanquantile(ks, 0.95))
    conf_med = float(np.median([r["argus_share"] for r in rows])); res = dict(segments=seginfo, n=len(rows), conf_median=conf_med, pairs={})
    for nm, (a, b, sel) in {"argus|reader (parent model, not independent)": ("argus", "reader", lambda r: True), "argus|ink9um128 (independent)": ("argus", "ink9um128", lambda r: True),
                            "argus|ink9um128, confident argus letters": ("argus", "ink9um128", lambda r: r["argus_share"] >= conf_med), "control: argus|ink9um128 read 380 px along": ("argus", "ink9um128_shift", lambda r: r["shift_ok"]),
                            "same points, unshifted (control's letters)": ("argus", "ink9um128", lambda r: r["shift_ok"])}.items():
        ag, ch, kk, n = pooled(a, b, sel); res["pairs"][nm] = dict(agree=float(ag), chance=float(ch), kappa=float(kk), n=int(n), kappa_ci=ci(a, b, sel)); print(nm, res["pairs"][nm], flush=True)
    res["per_segment"] = {s: dict(n=sum(r["seg"] == s for r in rows), kappa_argus_ink9um=float(pooled("argus", "ink9um128", segs_=[s])[2])) for s in segs}
    json.dump(dict(summary=res, rows=rows), open(f"{O}/xmodel_pub.json", "w"), indent=1)
    L = [f"All unread segments with published maps: {len(rows)} letters at argus-v3 centre peaks in {len(segs)} segments (peaks >= {NMS // 2 * 4 + 4} px apart), read by LetterSeg on each map", "", "| Pair | letters | same letter | chance (within segment) | kappa (90% CI, segments resampled) |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['agree']:.2f} | {v['chance']:.2f} | {v['kappa']:+.2f} ({v['kappa_ci'][0]:+.2f} to {v['kappa_ci'][1]:+.2f}) |" for k, v in res["pairs"].items()]
    L += ["", "Per segment (letters, kappa argus|ink9um128): " + "; ".join(f"{s} {v['n']} {v['kappa_argus_ink9um']:+.2f}" for s, v in res["per_segment"].items())]
    open(f"{O}/xmodel_pub.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
