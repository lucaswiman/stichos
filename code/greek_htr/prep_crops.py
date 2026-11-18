"""Extract glyph crops from ICDAR2023 HomerComp (train + test answers) into npz.
Each crop: square window centred on bbox, side = max(w,h)*(1+2*MARGIN), resized to S x S gray uint8.
Also extracts background patches (no bbox overlap) for a 'noise' class."""
import json, sys, os, random
import numpy as np, cv2

ROOT = sys.argv[1]  # .../icdar2023_homercomp/ds
OUT = sys.argv[2]
S, MARGIN = 128, 0.25
LETTERS = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ")
NAME2IDX = {l: i for i, l in enumerate(LETTERS)}
NAME2IDX.update({"Σ": NAME2IDX["Ϲ"], "C": NAME2IDX["Ϲ"], "K": NAME2IDX["Κ"], "A": NAME2IDX["Α"]})
rng = random.Random(0)

def run(jsonpath, imgroot, use_img_url):
    d = json.load(open(jsonpath))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    by_img = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    X, Y, M, B = [], [], [], []
    for im in d["images"]:
        rel = im["img_url"].replace("images/homer2/", "images/") if use_img_url else im["file_name"]
        p = os.path.join(imgroot, rel.lstrip("./"))
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            print("missing", p); continue
        H, W = g.shape
        anns = by_img.get(im["id"], [])
        sides = []
        for a in anns:
            n = cats[a["category_id"]]; n = n if n in NAME2IDX else n.upper()
            if n not in NAME2IDX: continue
            x, y, w, h = a["bbox"]
            if w < 4 or h < 4: continue
            side = max(w, h) * (1 + 2 * MARGIN); sides.append(max(w, h))
            cx, cy = x + w / 2, y + h / 2
            M_ = np.float32([[S / side, 0, S / 2 - cx * S / side], [0, S / side, S / 2 - cy * S / side]])
            crop = cv2.warpAffine(g, M_, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
            X.append(crop); Y.append(NAME2IDX[n]); M.append(im["id"])
        # background patches
        if sides:
            med = float(np.median(sides)); boxes = np.array([a["bbox"] for a in anns], float)
            got = 0
            for _ in range(200):
                if got >= max(5, len(sides) // 10): break
                side = med * rng.uniform(1.0, 1.8)
                x0, y0 = rng.uniform(0, W - side), rng.uniform(0, H - side)
                ov = (boxes[:, 0] < x0 + side) & (boxes[:, 0] + boxes[:, 2] > x0) & (boxes[:, 1] < y0 + side) & (boxes[:, 1] + boxes[:, 3] > y0)
                if ov.any(): continue
                M_ = np.float32([[S / side, 0, -x0 * S / side], [0, S / side, -y0 * S / side]])
                B.append(cv2.warpAffine(g, M_, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)); got += 1
    return np.array(X), np.array(Y), np.array(M), np.array(B)

all_ = run(f"{ROOT}/2a.Training/HomerCompTraining.json", f"{ROOT}/2a.Training", False)
# The 2c.Answers image ids do not line up with its image list (crops land on blank areas), so instead
# hold out whole manuscripts (txt directories) from the training json as validation.
d = json.load(open(f"{ROOT}/2a.Training/HomerCompTraining.json"))
txt = {im["id"]: im["file_name"].split("/")[3] for im in d["images"]}
texts = sorted(set(txt.values())); random.Random(1).shuffle(texts); val_texts = set(texts[: len(texts) // 7])
isva = np.array([txt[m] in val_texts for m in all_[2]])
tr = (all_[0][~isva], all_[1][~isva], all_[2][~isva], all_[3])
te = (all_[0][isva], all_[1][isva], all_[2][isva], all_[3][:200])
print("val texts", sorted(val_texts))
np.savez_compressed(OUT, Xtr=tr[0], Ytr=tr[1], Mtr=tr[2], Btr=tr[3], Xva=te[0], Yva=te[1], Mva=te[2], Bva=te[3], letters=np.array(LETTERS))
print("train", tr[0].shape, tr[3].shape, "val", te[0].shape, te[3].shape)
