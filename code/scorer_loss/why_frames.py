"""Per-frame view of the starting map on both regions: does the handwriting scorer (Idea 5) know which 1 cm frames are already readable?
For a grid of overlapping 1 cm frames: Idea 5 value of the starting map, its agreement with the standard map (dense yardstick), and the
Idea 5 value of the standard map on the same frame. Left = the half the adaptation trains on."""
import sys, os, json, numpy as np, torch, cv2, torch.nn.functional as F
from scipy.stats import spearmanr
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages, holdout as Ho
R = pages.R; S = f"{R}/outputs/scorer_loss"; dev = torch.device("cuda"); i5 = Ho.idea5_fn("idea5_linear"); cur = Ho.arm_fn("R192")
def fr(P, pos): P = torch.from_numpy(P).to(dev); return pages.soft_rank(F.interpolate(torch.stack([P[y:y + 1024, x:x + 1024] for y, x in pos])[:, None], size=192, mode="area"))[:, 0].cpu().numpy()
for reg, A, pd in (("region 1", "A2", "pilot"), ("region 2", "A2_r2", "pilot_r2")):
    C = np.load(f"{S}/{pd}/canon.npy").astype(np.float32) if reg != "region 1" else cv2.resize(cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    P0 = np.load(f"{S}/{A}/none/map000.npy").astype(np.float32); Cb, Pb = cv2.GaussianBlur(C, (0, 0), 10), cv2.GaussianBlur(P0, (0, 0), 10)
    for half, xs in (("left", (0, 256, 512)), ("right", (1536, 1792, 2048))):
        pos = [(y, x) for y in range(0, 2049, 256) for x in xs]; s = i5(fr(P0, pos)); sc = i5(fr(C, pos)); c2 = cur(fr(P0, pos)); ag = np.array([np.corrcoef(Pb[y:y + 1024, x:x + 1024].ravel()[::11], Cb[y:y + 1024, x:x + 1024].ravel()[::11])[0, 1] for y, x in pos])
        print(f"{reg} {half}: {len(pos)} frames | start map Idea 5: mean {s.mean():+.2f}, min {s.min():+.2f}, max {s.max():+.2f}, share below 0.5: {np.mean(s < 0.5):.2f} | agreement with standard map: mean {ag.mean():.2f}, min {ag.min():.2f} | Idea 5 of the standard map: mean {sc.mean():+.2f} | Spearman(Idea 5 of start frame, its agreement) {spearmanr(s, ag)[0]:+.2f}; current scorer {spearmanr(c2, ag)[0]:+.2f}")
        print("   Idea 5 by frame row (top to bottom), 3 columns:", " | ".join(" ".join("%+.1f" % v for v in s[i:i + 3]) for i in range(0, len(s), 3)))
        print("   agreement by frame row:                        ", " | ".join(" ".join("%.2f" % v for v in ag[i:i + 3]) for i in range(0, len(ag), 3)))
