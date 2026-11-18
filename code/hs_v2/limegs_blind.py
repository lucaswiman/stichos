"""Build the BLIND LimeGS tile set (class-balanced subsample) + key, and the full window list for scoring.
Rendering matches outputs/labeler/tiles: white=ink, clip(p/0.9), 640x640 grey PNG."""
import json, numpy as np, cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
R = "/home/lucaswiman/personal/scrollprize"
LAB = f"{R}/data/limegs_labels"; MAPS = f"{R}/data/limegs_panels"
OUTB = f"{R}/outputs/hs_v2/limegs_blind"; OUTK = f"{R}/outputs/hs_v2/limegs_key"
rows = [json.loads(l) for l in open(f"{LAB}/train_labels.jsonl")] + [json.loads(l) for l in open(f"{LAB}/fiber_negatives_50.jsonl")]
rows = [r for r in rows if r["scroll"] == "s1" and r["label"] in ("positive", "negative")]
panels = {}
def panel(p):
    if p not in panels: panels[p] = np.array(Image.open(f"{MAPS}/{p}.jpg").convert("L"))
    return panels[p]
def window(r):
    im = panel(r["panel_or_segment"]); w = r["win"]
    c = im[r["y"]:r["y"] + w, r["x"]:r["x"] + w].astype(np.float32) / 255.0
    if c.shape != (w, w): c = np.pad(c, ((0, w - c.shape[0]), (0, w - c.shape[1])))
    return c
for r in rows:
    c = window(r); r["ink_mean"] = float(c.mean()); r["valid_frac"] = float((c > 0.02).mean())
json.dump(rows, open(f"{OUTK}/all_windows.json", "w"), indent=0)
rng = np.random.default_rng(20261116)
pos = [r for r in rows if r["label"] == "positive"]; neg = [r for r in rows if r["label"] == "negative"]
sel = [pos[i] for i in rng.choice(len(pos), 75, replace=False)] + [neg[i] for i in rng.choice(len(neg), 75, replace=False)]
order = rng.permutation(len(sel)); key = []
for t, i in enumerate(order):
    r = sel[i]; c = window(r)
    g = (cv2.resize(np.clip(c / 0.9, 0, 1), (640, 640), interpolation=cv2.INTER_LINEAR) * 255).astype(np.uint8)
    cv2.imwrite(f"{OUTB}/tiles/{t:03d}.png", g)
    key.append(dict(tile=f"{t:03d}", id=r["id"], label=r["label"], round=r["round"], weight=r["weight"],
                    panel=r["panel_or_segment"], y=r["y"], x=r["x"], win=r["win"], source_file=r["source_file"]))
json.dump(key, open(f"{OUTK}/key.json", "w"), indent=1)
print(len(rows), "usable windows;", len(key), "blind tiles")
