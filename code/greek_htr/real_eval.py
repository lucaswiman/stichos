"""Evaluation on REAL ink-prediction crops (eval only)."""
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
P = "/home/lucaswiman/personal/scrollprize"
HFLIP_ASYM = set("ΡΕϹΝΚΓΒΖ")       # letters that change identity / become non-letters under mirror
ROT_ASYM = set("ΡΤΕϹΠΩ")       # ... under 180-degree rotation

def _font(sz):
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try: return ImageFont.truetype(f, sz)
        except Exception: pass
    return ImageFont.load_default()

def real_eval(predict, LETTERS, OUT, dev, tag=""):
    d = np.load(f"{P}/data/greek_htr/eval_real.npz")
    X = torch.from_numpy(d["X"]).float().unsqueeze(1).to(dev); Y = d["Y"]; conf = d["conf"]; names = d["names"]
    Bl = torch.from_numpy(d["blank"]).float().unsqueeze(1).to(dev)
    BB = torch.from_numpy(d["blobblank"]).float().unsqueeze(1).to(dev)
    NOISE = len(LETTERS) - 1
    res = {}
    for tta in (False, True):
        sfx = "_tta" if tta else ""
        p = predict(X, tta=tta).cpu().numpy(); pred = p.argmax(1); pmax = p.max(1)
        s1 = np.array([n.startswith("s1_") for n in names]); hi = conf == "high"
        res[f"s1_acc{sfx}"] = round(float((pred[s1] == Y[s1]).mean()), 3)
        res[f"s1_acc_highconf{sfx}"] = round(float((pred[s1 & hi] == Y[s1 & hi]).mean()), 3)
        off = np.array([n.startswith("s1off_") for n in names]); allr = s1 | off
        res[f"off_acc{sfx}"] = round(float((pred[off] == Y[off]).mean()), 3)
        res[f"all_s1_acc{sfx}"] = round(float((pred[allr] == Y[allr]).mean()), 3)
        res[f"all_s1_n"] = int(allr.sum())
        res[f"all_s1_acc_highconf{sfx}"] = round(float((pred[allr & hi] == Y[allr & hi]).mean()), 3)
        res[f"s1_top3{sfx}"] = round(float(np.mean([Y[i] in np.argsort(-p[i])[:3] for i in np.where(s1)[0]])), 3)
        for i in np.where(~allr)[0]:
            res[f"{names[i][:5]}{sfx}"] = f"{LETTERS[pred[i]]} {pmax[i]:.2f} (p_true={p[i, Y[i]]:.2f})"
        pb = predict(Bl, tta=tta).cpu().numpy()
        res[f"blank_letter_rate{sfx}"] = round(float(((pb.argmax(1) != NOISE) & (pb.max(1) > 0.5)).mean()), 3)
        pbb = predict(BB, tta=tta).cpu().numpy()
        res[f"blobblank_letter_rate{sfx}"] = round(float(((pbb.argmax(1) != NOISE) & (pbb.max(1) > 0.5)).mean()), 3)
        # mirrored / rotated controls on the real letters
        Xh = X.flip(3); ph = predict(Xh, tta=tta).cpu().numpy()
        asym = np.array([LETTERS[y] in HFLIP_ASYM for y in Y])
        res[f"mirror_letter_rate{sfx}"] = round(float(((ph.argmax(1) != NOISE) & (ph.max(1) > 0.5)).mean()), 3)
        res[f"mirror_asym_letter_rate{sfx}"] = round(float(((ph[asym].argmax(1) != NOISE) & (ph[asym].max(1) > 0.5)).mean()), 3)
        res[f"mirror_asym_same_label{sfx}"] = round(float((ph[asym].argmax(1) == Y[asym]).mean()), 3)
        Xr = X.flip(2).flip(3); pr = predict(Xr, tta=tta).cpu().numpy()
        rasym = np.array([LETTERS[y] in ROT_ASYM for y in Y])
        res[f"rot180_asym_same_label{sfx}"] = round(float((pr[rasym].argmax(1) == Y[rasym]).mean()), 3)
        res[f"rot180_letter_rate{sfx}"] = round(float(((pr.argmax(1) != NOISE) & (pr.max(1) > 0.5)).mean()), 3)
        # tile-shuffled control: same strokes/blob statistics, letter shape destroyed (4x4 tiles permuted)
        g = torch.Generator().manual_seed(7); T = 4; t = 128 // T
        tiles = X.unfold(2, t, t).unfold(3, t, t).reshape(len(X), 1, T * T, t, t)
        perm = torch.stack([torch.randperm(T * T, generator=g) for _ in range(len(X))]).to(X.device)
        tiles = torch.stack([tiles[i, :, perm[i]] for i in range(len(X))])
        Xs = tiles.reshape(len(X), 1, T, T, t, t).permute(0, 1, 2, 4, 3, 5).reshape(len(X), 1, 128, 128)
        ps = predict(Xs, tta=tta).cpu().numpy()
        res[f"shuffled_letter_rate{sfx}"] = round(float(((ps.argmax(1) != NOISE) & (ps.max(1) > 0.5)).mean()), 3)
        # calibration on real letters
        ok = pred == Y
        res[f"real_mean_conf_correct{sfx}"] = round(float(pmax[ok].mean()), 3) if ok.any() else None
        res[f"real_mean_conf_wrong{sfx}"] = round(float(pmax[~ok].mean()), 3) if (~ok).any() else None
        if not tta:
            # annotated sheet: letters, mirrored letters, blanks
            rows = [(X, p, Y, "real"), (Xh, ph, None, "mirror"), (Xs, ps, None, "shuffled"), (Bl, pb, None, "blank"), (BB, pbb, None, "blobblank")]
            S = 128; cols = 11; font = _font(15)
            ims = []
            for xx, pp, yy, kind in rows:
                n = len(xx); r = (n + cols - 1) // cols
                canvas = Image.new("RGB", (cols * S, r * (S + 36)), (40, 40, 40)); dr = ImageDraw.Draw(canvas)
                for i in range(n):
                    im = Image.fromarray((xx[i, 0].cpu().numpy() * 255).astype(np.uint8)).convert("RGB")
                    cx, cy = (i % cols) * S, (i // cols) * (S + 36)
                    canvas.paste(im, (cx, cy))
                    top = np.argsort(-pp[i])[:2]
                    t1 = f"{LETTERS[top[0]]}{pp[i, top[0]]:.2f} {LETTERS[top[1]]}{pp[i, top[1]]:.2f}"
                    col = (255, 255, 255)
                    if yy is not None:
                        col = (80, 255, 80) if top[0] == yy[i] else (255, 90, 90)
                        t1 = f"gt {LETTERS[yy[i]]}|" + t1
                    dr.text((cx + 2, cy + S + 2), t1, fill=col, font=font)
                    dr.text((cx + 2, cy + S + 18), kind if yy is None else str(conf[i]), fill=(180, 180, 180), font=font)
                ims.append(canvas)
            Wd = max(i.size[0] for i in ims); Ht = sum(i.size[1] for i in ims) + 10 * len(ims)
            sheet = Image.new("RGB", (Wd, Ht), (0, 0, 0)); y0 = 0
            for i in ims: sheet.paste(i, (0, y0)); y0 += i.size[1] + 10
            sheet.save(f"{OUT}/real_eval{tag}.png")
            res["s1_preds"] = " ".join(f"{LETTERS[Y[i]]}->{LETTERS[pred[i]]}" for i in np.where(s1)[0])
    return res
