"""Does the letter model's response depend on the true ARRANGEMENT of the map, and does that separate writing from mesh? (2026-11-19)
For 1 cm frames of several maps of one region (standard model, weak start, maps collapsed by the handwriting gradient), LetterSeg's centre
strength (mean of its 40 strongest centre responses, the quantity the gradient route pushes up) is measured on the frame as it is and on the
same frame with its 128 px blocks (the ink model's own tiles, 1.2 mm) shuffled, or each turned by a random quarter turn, or 256 px blocks shuffled.
A rearranged frame holds exactly the same tile outputs. If writing loses much more than mesh under rearrangement, then
'response on the true arrangement minus response on the rearranged one' is an objective that mesh cannot raise but letters can.
usage: A2_REGION=rK arrange_probe.py LETTERSEG_TAG name=path.npy ..."""
import sys, os, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
from a2_common import *
import letterseg as LSM, pages as PG
net = LSM.load(sys.argv[1]); rng = np.random.default_rng(0); frames = [(int(rng.integers(0, 2049)), int(rng.integers(0, 2049))) for _ in range(48)]
def blocks(P, b): n = 1024 // b; return P.view(n, b, n, b).permute(0, 2, 1, 3).reshape(n * n, b, b)
def unblocks(B, b): n = 1024 // b; return B.view(n, n, b, b).permute(0, 2, 1, 3).reshape(1024, 1024)
def shuf(P, b, g): B = blocks(P, b); return unblocks(B[torch.randperm(len(B), generator=g, device=P.device)], b)
def turn(P, b, g): B = blocks(P, b); k = torch.randint(0, 4, (len(B),), generator=g, device=P.device); return unblocks(torch.stack([torch.rot90(x, int(kk), (0, 1)) for x, kk in zip(B, k)]), b)
@torch.no_grad()
def ctr(P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); h = torch.sigmoid(zh.float())[0, 0]; pc = F.softmax(zc.float(), 1)[0]
    return float(h.flatten().topk(40).values.mean()), float((h > 0.5).sum())
print("%-22s %8s | %8s %8s %8s | letters found (centre > 0.5): %6s %6s" % ("map", "as is", "shuf128", "turn128", "shuf256", "as is", "shuf128"))
for a in sys.argv[2:]:
    name, path = a.split("=", 1); M = np.load(path).astype(np.float32) if path.endswith(".npy") else None; M = torch.from_numpy(M).cuda(); g = torch.Generator(device="cuda"); g.manual_seed(0); rows = []
    for fy, fx in frames:
        P = M[fy:fy + 1024, fx:fx + 1024]; rows.append((ctr(P) + ctr(shuf(P, 128, g)) + ctr(turn(P, 128, g)) + ctr(shuf(P, 256, g))))
    r = np.array(rows).mean(0); print("%-22s %8.3f | %8.3f %8.3f %8.3f | %6.1f %6.1f   drop under shuf128: %.3f" % (name, r[0], r[2], r[4], r[6], r[1], r[3], r[0] - r[2]), flush=True)
