import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a3_common import *
regs = regions(); m, _ = load_public(); base = np.load(f"{L3O}/../E6/maps/base.npy")
print("n adapt/hold", len(ADAPT), len(HOLD), SCROLL[:3], IDX[:10])
P = eval_maps(m, regs); np.save(f"{A3}/map_src.npy", P); ap = metrics(P); apb = metrics(base)
print("max abs diff vs base.npy", float(np.abs(P.astype(np.float32) - base.astype(np.float32)).max()), "mean AP mine", ap.mean(), "base.npy", apb.mean())
# differentiable frame_logits forward: single tiling, no blending, phase 0
aps = []
with torch.no_grad():
    for i in range(48):
        v = train_vol(regs[i]); out = []
        for ph in [(0, 0), (64, 64)]:
            out.append(frame_logits(m, v, 64, 64, np.array(ph)).sigmoid().cpu().numpy())
        aps.append([truth(o, LAB[i])["ap"] for o in out])
aps = np.array(aps); print("frame_logits tiling AP phase0 %.4f phase64 %.4f" % tuple(aps.mean(0)))
