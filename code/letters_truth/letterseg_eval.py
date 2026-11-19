"""Evaluate LetterSeg on real Scroll 1 maps against the 161 verified letters, and write its traced pixels as label files.
For each region the model whose training noise did not include that region is used (fold A: r1, r2, r7; fold B: r3, r4, r6).
Per region and map: letters identified when told where (class votes inside each true box, weighted by the model's ink output); letters found
and identified unaided (the N strongest centre peaks at least 220 px apart, N = true letters in the region); for the weak map also how well
the ink output separates the weak map's real strokes from false ones (AUROC) and its agreement with the standard map.
Label files (outputs/letterseg/lab_<kind>_<reg>.npy, uint8 0 unlabelled / 1 background / 2 ink), made from the weak map only:
  ink     : ink where the ink output >= 0.6, background where <= 0.1
  letters : as 'ink', but ink is kept only where the model also sees a letter there (letter-ness >= 0.5); other ink is left unlabelled
usage: letterseg_eval.py TAG_A TAG_B [extra_map_name=path_template_with_{reg}] ...  -> outputs/letterseg/eval_<TAG_A>.md / .json"""
import sys, json, numpy as np, torch, torch.nn.functional as F, cv2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/letterseg"
sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scorer_loss")
sys.path.insert(0, f"{R}/code/greek_htr")
import letterseg as LS, dense_lib as DL, pages, evaluate as E
from sklearn.metrics import roc_auc_score
LET = LS.LET; dev = "cuda"; FOLD = dict(r1=0, r2=0, r7=0, r3=1, r4=1, r6=1); tags = sys.argv[1:3]; nets = [LS.load(t) for t in tags]
T = [t for t in json.load(open(f"{R}/outputs/letters_truth/truth.json")) if t["ed_status"] in ("r", "u")]; regs = sorted(set(t["reg"] for t in T))
CLF = []
for r_ in ["A_plain", "B_curriculum", "C_realbg", "F_curriculum_center"]: E.load(f"{R}/outputs/greek_htr/runs/{r_}"); CLF.append((E.m, E.a, E.variant, E.unet))
def name_letters(img, pts):
    """the single-letter classifier ensemble applied at given centres (map px), windows of 500 and 650 px -> class index per point"""
    if not pts: return []
    ps = 0
    for sd in (500, 650):
        X = torch.from_numpy(np.stack([cv2.warpAffine(img, np.float32([[128 / sd, 0, 64 - x * 128 / sd], [0, 128 / sd, 64 - y * 128 / sd]]), (128, 128), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for x, y in pts]))[:, None].to(dev)
        for m, a, v, u in CLF: E.m, E.a, E.variant, E.unet = m, a, v, u; ps = ps + E.predict(X)[:, :24]
    return ps.argmax(1).tolist()
@torch.no_grad()
def infer(net, P):
    Pt = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).to(dev); H = P.shape[0]; h = H // 4; ink = torch.zeros(H, H, device=dev); n = torch.zeros(H, H, device=dev); cls = torch.zeros(25, h, h, device=dev); ctr = torch.zeros(h, h, device=dev); n4 = torch.zeros(h, h, device=dev)
    for y in range(0, H - 1023, 256):
        for x in range(0, H - 1023, 256):
            zi, zc, zh = net(pages.soft_rank(F.interpolate(Pt[y:y + 1024, x:x + 1024][None, None], size=192, mode="area")).view(1, 1, 192, 192))
            ink[y:y + 1024, x:x + 1024] += F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0]; n[y:y + 1024, x:x + 1024] += 1
            cls[:, y // 4:y // 4 + 256, x // 4:x // 4 + 256] += F.interpolate(F.softmax(zc.float(), 1), size=256, mode="bilinear", align_corners=False)[0]
            ctr[y // 4:y // 4 + 256, x // 4:x // 4 + 256] += F.interpolate(torch.sigmoid(zh.float()), size=256, mode="bilinear", align_corners=False)[0, 0]; n4[y // 4:y // 4 + 256, x // 4:x // 4 + 256] += 1
    return ink / n, cls / n4, ctr / n4
def read(ink, cls, ctr, Tr, img):
    w = F.avg_pool2d(ink[None, None], 4)[0, 0]; y = [LET.index(t["ed"]) for t in Tr]; told = 0
    for t, yy in zip(Tr, y):
        a, b, c, d = t["y0"] // 4, t["y1"] // 4 + 1, t["x0"] // 4, t["x1"] // 4 + 1; told += int((cls[:24, a:b, c:d] * w[a:b, c:d]).sum((1, 2)).argmax()) == yy
    pk = (ctr == F.max_pool2d(ctr[None, None], 111, 1, 55)[0, 0]) & (ctr > 0.02); ys, xs = torch.nonzero(pk, as_tuple=True); order = torch.argsort(ctr[ys, xs], descending=True)[:len(Tr)]; found = set(); ident = set(); dets = []
    for i in order.tolist():
        cy, cx = int(ys[i]), int(xs[i]); a, b, c, d = max(cy - 24, 0), cy + 25, max(cx - 24, 0), cx + 25; sc = (cls[:24, a:b, c:d] * w[a:b, c:d]).sum((1, 2)); k = int(sc.argmax()); dets.append(dict(x=cx * 4 + 2, y=cy * 4 + 2, ch=LET[k], centre=float(ctr[cy, cx]), share=float(sc[k] / sc.sum().clamp(min=1e-6))))
        for j, t in enumerate(Tr):
            if t["x0"] <= cx * 4 + 2 <= t["x1"] and t["y0"] <= cy * 4 + 2 <= t["y1"]:
                found.add(j); ident.add(j) if k == y[j] else None; break
    kc = name_letters(img, [(d_["x"], d_["y"]) for d_ in dets]); ident2 = set()
    for d_, k in zip(dets, kc):
        d_["ch_classifier"] = LET[k]
        for j, t in enumerate(Tr):
            if t["x0"] <= d_["x"] <= t["x1"] and t["y0"] <= d_["y"] <= t["y1"]:
                ident2.add(j) if k == y[j] else None; break
    return told, len(found), len(ident), dets, len(ident2)
res = {}; names = None
for reg in regs:
    net = nets[FOLD[reg]]; Tr = [t for t in T if t["reg"] == reg]; C = DL.canon(reg); P0 = np.load(f"{R}/outputs/scorer_loss/wtl/P0_{reg}.npy").astype(np.float32); maps = {"standard map": C, "weak map": P0}
    for a in sys.argv[3:]: n_, p_ = a.split("=", 1); maps[n_] = np.load(p_.format(reg=reg)).astype(np.float32)
    names = list(maps)
    for name, img in maps.items():
        ink, cls, ctr = infer(net, img); told, found, ident, dets, ident2 = read(ink, cls, ctr, Tr, img); r = dict(n=len(Tr), told=told, found=found, ident=ident, ident_clf=ident2)
        if name == "weak map":
            ne = np.load(f"{DL.pilot(reg)}/s1_ds4_16pl.npy", mmap_mode="r"); ne = np.asarray(ne[:, :, ::4]).max(-1) > 0; V = ink.cpu().numpy(); st = (P0 > 0.5) & ne; yes = st & (C > 0.5); no = st & (C < 0.2); sel = yes | no; ref = DL.Ref(reg)
            r.update(auroc=float(roc_auc_score(yes[sel][::17], V[sel][::17])), agree_weak=ref(P0)["all"], agree_ink=ref(V)["all"], agree_blur=ref(cv2.GaussianBlur(P0, (0, 0), 30))["all"])
            letness = F.interpolate((1 - cls[24])[None, None], size=V.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            for kind, keep in (("ink", V >= 0.6), ("letters", (V >= 0.6) & (letness >= 0.5))):
                lab = np.zeros(V.shape, np.uint8); lab[(V <= 0.1) & ne] = 1; lab[keep & ne] = 2; np.save(f"{O}/lab_{kind}_{tags[0]}_{reg}.npy", lab); k = lab == 2
                r[f"lab_{kind}"] = dict(ink_area=float(k.mean()), precision=float((C[k] > 0.5).mean()) if k.any() else None, recall=float(k[C > 0.5].mean()), bg_area=float((lab == 1).mean()), bg_real=float((C[lab == 1] > 0.5).mean()))
            np.save(f"{O}/ink_{tags[0]}_{reg}_weak.npy", V.astype(np.float16)); json.dump(dets, open(f"{O}/letters_{tags[0]}_{reg}_weak.json", "w"), ensure_ascii=False)
        if name == "standard map": json.dump(dets, open(f"{O}/letters_{tags[0]}_{reg}_standard.json", "w"), ensure_ascii=False)
        res[f"{reg}|{name}"] = r; print(reg, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(res, open(f"{O}/eval_{tags[0]}.json", "w"), indent=1); tot = lambda n_, k: sum(res[f"{r}|{n_}"][k] for r in regs); N = tot(names[0], "n")
L = [f"LetterSeg ({tags[0]} / {tags[1]}), {N} verified letters in {len(regs)} regions", "", "| Map | told where (its own letter output) | unaided: letters found | found and identified, its own letter output | found by it, named by the single-letter classifier |", "|---|---|---|---|---|"] + [f"| {n_} | {tot(n_, 'told')} | {tot(n_, 'found')} | {tot(n_, 'ident')} | {tot(n_, 'ident_clf')} |" for n_ in names]
L += ["", "Weak map, ink output: " + "; ".join(f"{r} AUROC {res[r + '|weak map']['auroc']:.2f}, agreement {res[r + '|weak map']['agree_weak']:.2f} -> {res[r + '|weak map']['agree_ink']:.2f} (blur {res[r + '|weak map']['agree_blur']:.2f})" for r in regs)]
L += ["", "Label files from the weak map (precision = share of labelled ink that is real; recall = share of real ink labelled):"] + [f"- {kind}: " + "; ".join(f"{r} precision {res[r + '|weak map']['lab_' + kind]['precision'] or 0:.2f} recall {res[r + '|weak map']['lab_' + kind]['recall']:.2f}" for r in regs) for kind in ("ink", "letters")]
open(f"{O}/eval_{tags[0]}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
