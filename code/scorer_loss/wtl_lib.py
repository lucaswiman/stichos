"""Where-to-look helpers: score 1 cm frames of an ink map with the handwriting scorer and choose letter-sized boxes for a person to label.
frame_values(P, pos, fn): scorer value of each 1024 px frame (pos = [(y, x)]) of map P, via the scorer's usual input (192 px soft-rank map).
pick_boxes(P0, nonempty, K, mode, seed, fn): K non-overlapping 416 px (4 mm) boxes.
  mode 'rand'  : anywhere on non-empty CT (no knowledge of where text is)
  mode 'score' : boxes where the map already shows something (>= 5% of the box above 0.5), ordered by the scorer value of the 1 cm frame
                 centred on the box (highest first). Uses only the map, no labels."""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
B = 416
def frame_values(P, pos, fn):
    import pages
    P = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).cuda(); out = []
    for i in range(0, len(pos), 64):
        S = pages.soft_rank(F.interpolate(torch.stack([P[y:y + 1024, x:x + 1024] for y, x in pos[i:i + 64]])[:, None], size=192, mode="area"))[:, 0].cpu().numpy(); out.append(np.asarray(fn(S)))
    return np.concatenate(out)
def greedy(cands, K):
    ch = []
    for y, x in cands:
        if all(abs(y - yy) >= B or abs(x - xx) >= B for yy, xx in ch): ch.append((y, x))
        if len(ch) == K: break
    return ch
def pick_boxes(P0, nonempty, K, mode, seed=0, fn=None):
    H, W = P0.shape; cands = [(y, x) for y in range(0, H - B + 1, 104) for x in range(0, W - B + 1, 104) if nonempty[y:y + B:8, x:x + B:8].mean() > 0.98]
    if mode == "rand": np.random.default_rng(100 + seed).shuffle(cands); return greedy(cands, K), None
    cands = [(y, x) for y, x in cands if (P0[y:y + B:2, x:x + B:2] > 0.5).mean() >= 0.05]
    fpos = [(int(np.clip(y + B // 2 - 512, 0, H - 1024)), int(np.clip(x + B // 2 - 512, 0, W - 1024))) for y, x in cands]; uniq = sorted(set(fpos)); val = dict(zip(uniq, frame_values(P0, uniq, fn)))
    order = sorted(range(len(cands)), key=lambda i: -val[fpos[i]]); ch = greedy([cands[i] for i in order], K); return ch, [float(val[fpos[cands.index(c)]]) for c in ch]
