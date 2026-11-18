"""Cut HomerComp papyrus pages (real hands, real line layout, letter boxes) into 320 px crops at the scorer's working scale
(median letter size 64 px, as in the ink-map frames). Same held-out manuscripts as the letter classifier (prep_crops.py).
-> data/greek_htr/pages_bank.npz: Xtr/Xva uint8 [N,320,320] gray, Ltr/Lva float32 [N,maxL,5] = (cx, cy, w, h, class) with class -1 padding."""
import json, os, random, unicodedata, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; ROOT = f"{R}/data/greek_htr/icdar2023_homercomp/ds"
LETTERS = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"); IDX = {l: i for i, l in enumerate(LETTERS)}; IDX.update({"Σ": IDX["Ϲ"], "C": IDX["Ϲ"], "K": IDX["Κ"], "A": IDX["Α"]})
def cls(name):
    n = "".join(c for c in unicodedata.normalize("NFD", name) if not unicodedata.combining(c)).upper().replace("Ϛ", "Ϲ")
    return IDX.get(n, IDX.get(name, -1))
d = json.load(open(f"{ROOT}/2a.Training/HomerCompTraining.json")); cats = {c["id"]: c["name"] for c in d["categories"]}
txt = {im["id"]: im["file_name"].split("/")[3] for im in d["images"]}; texts = sorted(set(txt.values())); random.Random(1).shuffle(texts); val_texts = set(texts[: len(texts) // 7])
by = {}
for a in d["annotations"]: by.setdefault(a["image_id"], []).append(a)
C, ST, H = 320, 160, 64; out = {"tr": ([], []), "va": ([], [])}; skipped = 0; unk = 0; tot = 0
for im in d["images"]:
    g = cv2.imread(os.path.join(f"{ROOT}/2a.Training", im["file_name"].lstrip("./")), cv2.IMREAD_GRAYSCALE); anns = by.get(im["id"], [])
    if g is None or len(anns) < 6: skipped += 1; continue
    L = []
    for a in anns:
        x, y, w, h = a["bbox"]; c = cls(cats[a["category_id"]]); tot += 1; unk += c < 0
        if w >= 4 and h >= 4: L.append((x + w / 2, y + h / 2, w, h, c))
    L = np.array(L, np.float32); s = H / float(np.median(np.maximum(L[:, 2], L[:, 3])))
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); L[:, :4] *= s
    pad = C // 4; g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE); L[:, :2] += pad; Hh, Ww = g.shape
    X, LL = out["va" if txt[im["id"]] in val_texts else "tr"]
    for y0 in list(range(0, max(1, Hh - C + 1), ST)):
        for x0 in list(range(0, max(1, Ww - C + 1), ST)):
            m = (L[:, 0] >= x0) & (L[:, 0] < x0 + C) & (L[:, 1] >= y0) & (L[:, 1] < y0 + C)
            if m.sum() < 4: continue
            crop = g[y0:y0 + C, x0:x0 + C]
            if crop.shape != (C, C): crop = cv2.copyMakeBorder(crop, 0, C - crop.shape[0], 0, C - crop.shape[1], cv2.BORDER_REPLICATE)
            l = L[m].copy(); l[:, 0] -= x0; l[:, 1] -= y0; X.append(crop); LL.append(l)
def pack(LL):
    mx = max(len(l) for l in LL); A = np.full((len(LL), mx, 5), -1, np.float32)
    for i, l in enumerate(LL): A[i, :len(l)] = l
    return A
np.savez_compressed(f"{R}/data/greek_htr/pages_bank.npz", Xtr=np.array(out["tr"][0]), Ltr=pack(out["tr"][1]), Xva=np.array(out["va"][0]), Lva=pack(out["va"][1]), letters=np.array(LETTERS))
print("train crops", len(out["tr"][0]), "val crops", len(out["va"][0]), "skipped pages", skipped, "unmapped annotations", unk, "of", tot, "max letters/crop", pack(out["tr"][1]).shape[1])
