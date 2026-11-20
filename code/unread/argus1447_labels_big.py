"""argus-v3 with larger tiles and test-time augmentation on the label grid of PHerc. 1447 w058 / w060 (2026-11-20). Our maps so far use
128 px tiles and no augmentation (AUC against the labels 0.856 / 0.760); the argus card uses 256 px tiles and 8-fold augmentation
(0.860 / 0.791 on the native render). Tiles of TILE px at stride TILE/2, Hann blend; augmentation = 4 rotations x flip, averaged in
probability. -> <wrap>/maps/argus<TILE>.npy (no augmentation) and argus<TILE>tta.npy, and their AUC / AP against the labels.
usage: argus1447_labels_big.py [TILE=256]"""
import sys, os, json, numpy as np, torch
from sklearn.metrics import roc_auc_score, average_precision_score
R = "/home/lucaswiman/personal/scrollprize"; TILE = int(sys.argv[1]) if len(sys.argv) > 1 else 256
for p in ("code/scorer_loss", "code/unread"): sys.path.insert(0, f"{R}/{p}")
os.environ["A2_CKPT"] = f"{R}/models/argus-v3/argus-v3.pth"
import a2_common as AC, teacher_model
model, _ = AC.load_model(train=False); wv = np.hanning(TILE + 2)[1:-1]; HW = torch.from_numpy(np.outer(wv, wv).astype(np.float32)).cuda(); BS = max(4, 96 * 128 * 128 // (TILE * TILE))
@torch.no_grad()
def run(ct, tta):
    h, w = ct.shape[:2]; P = TILE; v = torch.from_numpy(np.pad(ct, ((P, P), (P, P), (0, 0)), mode="reflect")[:, :, AC.FWD]).cuda().permute(2, 0, 1).contiguous()
    n0, n1 = v.shape[1], v.shape[2]; pos = [(y, x) for y in range(0, n0 - TILE + 1, TILE // 2) for x in range(0, n1 - TILE + 1, TILE // 2)]; acc = torch.zeros(n0, n1, device="cuda"); ws = torch.zeros(n0, n1, device="cuda")
    augs = [(k, f) for f in (False, True) for k in range(4)] if tta else [(0, False)]
    for s in range(0, len(pos), BS):
        x = torch.stack([v[:, y:y + TILE, x_:x_ + TILE] for y, x_ in pos[s:s + BS]]).float(); pr = torch.zeros(x.shape[0], TILE, TILE, device="cuda")
        for k, f in augs:
            xa = torch.rot90(x.flip(3) if f else x, k, (2, 3))
            with torch.autocast("cuda", dtype=torch.bfloat16): z = model(teacher_model.robust_mad(xa[:, None]))[:, 0].float()
            z = torch.rot90(z, -k, (1, 2)); pr += (z.flip(2) if f else z).sigmoid()
        pr /= len(augs)
        for (y, x_), p in zip(pos[s:s + BS], pr): acc[y:y + TILE, x_:x_ + TILE] += p * HW; ws[y:y + TILE, x_:x_ + TILE] += HW
    return (acc / ws.clamp_min(1e-6))[P:P + h, P:P + w].cpu().numpy()
import a1447_lib as LIB
res = {}
for w in LIB.WR:
    d = LIB.load(w); D = d["D"]; (y0, x0) = d["origin"]; h, wd = d["base"].shape; full = np.load(f"{D}/ct96.npy", mmap_mode="r"); ct = np.zeros((h, wd, 16), np.uint8); sub = np.asarray(full[y0:y0 + h, x0:x0 + wd]); ct[:sub.shape[0], :sub.shape[1]] = sub
    for tta in (False, True):
        n = f"argus{TILE}" + ("tta" if tta else ""); M = run(ct, tta).astype(np.float32); M[~d["ne"]] = 0; np.save(f"{D}/maps/{n}.npy", M.astype(np.float16)); y = d["lab"][d["msk"]]; p = M[d["msk"]]
        res.setdefault(n, {})[w] = (float(roc_auc_score(y, p)), float(average_precision_score(y, p))); print(w, n, "AUC %.3f AP %.3f" % res[n][w], flush=True)
json.dump(res, open(f"{R}/outputs/scorer_loss/argus1447_labels_big{TILE}" + os.environ.get("LABEL_SUF", "") + ".json", "w"), indent=1)   # LABEL_SEGS / LABEL_SUF: other labelled segments (a1447_lib.py)
