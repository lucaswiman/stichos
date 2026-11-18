"""Fidelity check: generated page frames (as the scorer sees them: soft rank maps) next to real ink-map frames."""
import sys, os, numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pages, bench
dev = torch.device("cuda"); torch.manual_seed(0); np.random.seed(0); pg = pages.Pages(dev, "va"); rows = []; lab = []
def tile(S): return np.concatenate([np.pad((np.clip(s, 0, 1) * 255).astype(np.uint8), 2, constant_values=90) for s in S], 1)
s1 = bench.B("s1"); o3 = bench.B("o3"); n1 = bench.names("s1"); n3 = bench.names("o3"); fr = [3, 12, 20, 27, 36, 45, 52, 60]
rows.append(tile(s1["S"][n1.index("base128")][fr].astype(np.float32))); lab.append("REAL Scroll 1 standard model")
rows.append(tile(s1["S"][n1.index("e3_noise40")][fr].astype(np.float32))); lab.append("REAL Scroll 1 noisy input")
rows.append(tile(o3["S"][n3.index("base")][[0, 6, 12, 18, 24, 30, 36, 42]].astype(np.float32))); lab.append("REAL other scrolls public model")
rows.append(tile(o3["S"][n3.index("l3_main_s80")][[0, 6, 12, 18, 24, 30, 36, 42]].astype(np.float32))); lab.append("REAL other scrolls weak checkpoint")
idx = torch.randint(0, len(pg.X), (8,), device=dev)
for L in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0):
    torch.manual_seed(1); np.random.seed(1); b = pg.sample(8, out=192, L=L, idx=idx); rows.append(tile(pages.soft_rank(b["P"])[:, 0].cpu().numpy())); lab.append(f"GENERATED level {L}")
torch.manual_seed(1); np.random.seed(1); b = pg.sample(8, out=192, L=0.0, idx=idx); rows.append(tile(b["clean"][:, 0].cpu().numpy())); lab.append("GENERATED clean mask")
out = []
for r, l in zip(rows, lab):
    bar = np.full((22, r.shape[1]), 30, np.uint8); cv2.putText(bar, l, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA); out += [bar, r]
cv2.imwrite(f"{pages.R}/outputs/scoring_eval/HW/pages_sheet.png", np.concatenate(out, 0)); print("ok", np.concatenate(out, 0).shape)
# letter-coordinate check: draw letter centres on a clean frame
torch.manual_seed(2); b = pg.sample(4, out=256, L=0.0, rot=45, mirror=False); im = []
for i in range(4):
    a = cv2.cvtColor((b["clean"][i, 0].cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for cx, cy, w, h, c in b["let"][i].cpu().numpy():
        if c >= 0: cv2.circle(a, (int(cx), int(cy)), 4, (0, 0, 255), -1); cv2.putText(a, "ABGDEZHQIKLMNXOPRCTYFXPW"[int(c)], (int(cx) + 5, int(cy) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    im.append(a)
cv2.imwrite(f"{pages.R}/outputs/scoring_eval/HW/pages_letters.png", np.concatenate(im, 1))
