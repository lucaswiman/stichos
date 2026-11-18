"""Cut every usable LimeGS window (S1, positive/negative) from the official ds8 panels into HS working resolution
(H = 64 px per letter; letter height 175 ds8 px as measured in handwriting_score/measure_scale.py, same 19.2 um ds8 pitch).
native = the labelled 512x512 ds8 window (~9.8 mm) -> 187 px; ctx = 2x2 cm (1024 ds8 px) centred on it -> 374 px
(the spec's 4 cm2 frame; B1 needs >= 2.8 line pitches so it is NaN on the 1 cm window)."""
import json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None
R = "/home/lucaswiman/personal/scrollprize"
H, H_DS8 = 64, 175.0
rows = json.load(open(f"{R}/outputs/hs_v2/limegs_key/all_windows.json"))
def area(a, n):
    return F.interpolate(torch.from_numpy(a.astype(np.float32))[None, None], size=(n, n), mode="area")[0, 0].numpy()
out = {k: [] for k in ("Pn", "Mn", "Pc", "Mc")}
cur = None
for r in sorted(range(len(rows)), key=lambda i: rows[i]["panel_or_segment"]):
    pass
order = sorted(range(len(rows)), key=lambda i: rows[i]["panel_or_segment"])
res = [None] * len(rows)
for i in order:
    r = rows[i]
    if cur != r["panel_or_segment"]:
        cur = r["panel_or_segment"]
        a = np.array(Image.open(f"{R}/data/limegs_panels/{cur}.jpg").convert("L"))
        v = ndi.binary_fill_holes(ndi.binary_closing(a > 0, np.ones((15, 15)), iterations=2))
        pad = 256; ap = np.pad(a, pad); vp = np.pad(v, pad)
        print(cur, a.shape, flush=True)
    y, x, w = r["y"] + pad, r["x"] + pad, r["win"]
    an = ap[y:y + w, x:x + w] / 255.0; vn = vp[y:y + w, x:x + w]
    ac = ap[y - w // 2:y + w + w // 2, x - w // 2:x + w + w // 2] / 255.0; vc = vp[y - w // 2:y + w + w // 2, x - w // 2:x + w + w // 2]
    nn_ = int(round(w * H / H_DS8)); nc = 2 * nn_
    Mn = area(vn, nn_) > 0.99; Mc = area(vc, nc) > 0.99
    res[i] = (area(an, nn_) * Mn, Mn, area(ac, nc) * Mc, Mc)
np.savez_compressed(f"{R}/outputs/hs_v2/limegs_frames.npz",
                    Pn=np.array([t[0] for t in res], np.float16), Mn=np.array([t[1] for t in res]),
                    Pc=np.array([t[2] for t in res], np.float16), Mc=np.array([t[3] for t in res]),
                    ids=np.array([r["id"] for r in rows]), label=np.array([r["label"] == "positive" for r in rows]))
print("saved", len(res), res[0][0].shape, res[0][2].shape)
