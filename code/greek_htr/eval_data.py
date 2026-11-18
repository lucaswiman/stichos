"""Build evaluation crops (128x128 float prob maps) from REAL ink predictions + background pool for variant C.
Eval-only: scroll crops are never used as labelled training data."""
import json, glob, os, numpy as np, cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
S = 128
P = "/home/lucaswiman/personal/scrollprize"
ann = json.load(open(f"{P}/code/greek_htr/real_letters.json"))
LETTERS = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"); L2I = {l: i for i, l in enumerate(LETTERS)}; L2I["Σ"] = L2I["Ϲ"]

def window(img, cx, cy, side):
    M = np.float32([[S / side, 0, S / 2 - cx * S / side], [0, S / side, S / 2 - cy * S / side]])
    return cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

full = np.asarray(Image.open(f"{P}/outputs/pred_20230702185753_big_y3584_x14336_12288.png")).astype(np.float32) / 255
X, Y, C, names = [], [], [], []
for l, x0, y0, x1, y1, conf in ann["scroll1"]:
    x0, y0, x1, y1 = [4 * v for v in (x0, y0, x1, y1)]
    X.append(window(full, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.5)); Y.append(L2I[l]); C.append(conf); names.append(f"s1_{l}_{x0//4}_{y0//4}")
off = np.load(f"{P}/data/greek_htr/official_ds8.npy").astype(np.float32) / 255
for l, x0, y0, x1, y1, conf in ann.get("official", []):
    X.append(window(off, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.5)); Y.append(L2I[l]); C.append(conf); names.append(f"s1off_{l}_{x0}_{y0}")
for l, reg, x0, y0, x1, y1, conf in ann["regions"]:
    a = np.load(f"{P}/outputs/llm_labels_hr/regions/{reg}/hr-prob.npy").astype(np.float32)
    X.append(window(a, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.5)); Y.append(L2I[l]); C.append(conf); names.append(f"reg_{l}_{reg[:30]}")
# blanks: scroll-1 inter-line bands (preview coords y~1840 and y~2595), small windows
B = []
for cy, side in [(1850, 260), (2595, 230)]:
    for cx in range(200, 2900, 280):
        B.append(window(full, 4 * cx, 4 * cy, 4 * side))
# blob-blanks: windows of teacher false-positive blobs next to the labelled C and T (visually checked: no letter strokes)
BB = []
for reg, wins in ann.get("blobblank", {}).items():
    a = np.load(f"{P}/outputs/llm_labels_hr/regions/{reg}/hr-prob.npy").astype(np.float32)
    for cx, cy, side in wins: BB.append(window(a, cx, cy, side))
np.savez_compressed(f"{P}/data/greek_htr/eval_real.npz", X=np.array(X), Y=np.array(Y), conf=np.array(C), names=np.array(names), blank=np.array(B), blobblank=np.array(BB))
bsheet = np.concatenate(BB, 1); Image.fromarray((bsheet * 255).astype(np.uint8)).save(f"{P}/outputs/greek_htr/eval_blobblank_sheet.png")
# background pool (other scrolls' hr-prob, excluding the two test regions), downsampled x12
pool = []
for f in sorted(glob.glob(f"{P}/outputs/llm_labels_hr/regions/*/hr-prob.npy")):
    reg = f.split("/")[-2]
    if reg in [r[1] for r in ann["regions"]]: continue
    a = np.load(f).astype(np.float32); v = np.load(f.replace("hr-prob", "hr-valid")).astype(bool) if os.path.exists(f.replace("hr-prob", "hr-valid")) else np.ones_like(a, bool)
    a = np.where(v, a, 0); a = cv2.resize(a, (a.shape[1] // 12, a.shape[0] // 12), interpolation=cv2.INTER_AREA)
    pool.append(a)
np.savez_compressed(f"{P}/data/greek_htr/bg_pool.npz", *pool)
print(len(X), len(B), len(pool))
# contact sheet
g = np.concatenate([np.array(X), np.array(B)[:len(X)]], 0) if len(B) >= len(X) else np.array(X)
n = len(g); cols = 11; rows = (n + cols - 1) // cols
sheet = np.zeros((rows * S, cols * S), np.float32)
for i, im in enumerate(g): sheet[(i // cols) * S:(i // cols + 1) * S, (i % cols) * S:(i % cols + 1) * S] = im
Image.fromarray((sheet * 255).astype(np.uint8)).save(f"{P}/outputs/greek_htr/eval_real_sheet.png")
print(names)
