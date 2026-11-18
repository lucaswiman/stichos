"""E6 contact sheet: per segment one frame: base | base+label overlay | mirror | rot90 | s0.84 | d0.75 (maps shown raw 0..1; mirror/rot90 shown after undo)."""
import sys, json, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; O = f"{R}/outputs/scoring_eval/E6"; L3 = f"{R}/outputs/scoring_eval/L3"
fr = json.load(open(f"{L3}/frames.json")); LAB = np.load(f"{L3}/frame_lab.npy"); cfg = ["base", "k3b_mirror", "k3c_rot90", "k1_s0.84", "k2_d0.75"]
M = {n: np.load(f"{O}/maps/{n}.npy") for n in cfg}; segs = []; 
for i, f in enumerate(fr):
    if f["seg"] not in [fr[j]["seg"] for j in segs]: segs.append(i)
rows = []; S = 300
for i in segs:
    b = M["base"][i].astype(np.float32); ov = np.stack([b * 255] * 3, -1); l = cv2.resize(LAB[i], (1024, 1024), interpolation=cv2.INTER_NEAREST)
    ov[l == 2] = ov[l == 2] * 0.4 + np.array([0, 0, 255]) * 0.6; ov[l == 1] = ov[l == 1] * 0.6 + np.array([255, 120, 0]) * 0.4  # BGR: ink red, bg blue
    tiles = [cv2.cvtColor((b * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), ov.astype(np.uint8)] + [cv2.cvtColor((M[n][i].astype(np.float32) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) for n in cfg[1:]]
    tiles = [cv2.resize(t, (S, S), interpolation=cv2.INTER_AREA) for t in tiles]
    cv2.putText(tiles[0], f"fr{i}", (5, 20), 0, 0.6, (0, 255, 0), 2)
    print(i, fr[i]["seg"][:28], "corr base vs", {n: round(float(np.corrcoef(b.ravel(), M[n][i].astype(np.float32).ravel())[0, 1]), 3) for n in cfg[1:]})
    rows.append(np.hstack(tiles))
hdr = np.zeros((26, rows[0].shape[1], 3), np.uint8)
for k, t in enumerate(["base", "base + labels (red ink, blue bg)"] + cfg[1:]): cv2.putText(hdr, t, (k * S + 5, 18), 0, 0.5, (255, 255, 255), 1)
cv2.imwrite(f"{O}/contact_sheet.png", np.vstack([hdr] + rows))
