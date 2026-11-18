import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/idea2")
import cv2; from score import *
nm = bench.names("s1").index("base128"); fr = [3, 12, 20, 27, 36, 45, 52, 60]; Sg = bench.B("s1")["S"][nm, fr].astype(np.float32)
x = torch.from_numpy(Sg).to(dev)[:, None]; letters = pages_letters = pages.Pages.__init__ and None
z = np.load(f"{R}/data/greek_htr/pages_bank.npz"); names = [str(c) for c in z["letters"]]
LAT = dict(zip(["alpha","beta","gamma","delta","epsilon","zeta","eta","theta","iota","kappa","lambda","mu","nu","xi","omicron","pi","rho","sigma","tau","upsilon","phi","chi","psi","omega"], "ABGDEZHQIKLMNXOPRSTYFCUW"))
tiles = []
for b in range(len(fr)):
    best = None
    for v in range(8):
        with torch.no_grad(): pr = torch.sigmoid(net(view(x[b:b + 1], v)).float())
        pk = peaks(pr, 0.2)[0]; tot = float(pr.max(1).values.sum() if False else (pk[:, 3].sum() if len(pk) else 0))
        # total peak confidence over peaks >= 0.1 for view choice
        pk1 = peaks(pr, 0.1)[0]; tot = float(pk1[:, 3].sum()) if len(pk1) else 0.0
        if best is None or tot > best[0]: best = (tot, v, pk)
    tot, v, pk = best; im = (view(x[b:b + 1], v)[0, 0].cpu().numpy() * 255).astype(np.uint8); im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    for c, i, j, p in pk:
        col = tuple(int(255 * q) for q in plt_c) if False else (0, int(255 * p), int(255 * (1 - p)))
        cv2.circle(im, (int(j * 8 + 4), int(i * 8 + 4)), 5, col, -1); lab = "ABGDEZHQIKLMNXOPRSTYFCUW"[int(c)]; lab = {"Q":"Th","C":"Ch","U":"Ps","W":"Om","Y":"Up","F":"Ph","X":"Xi"}.get(lab, lab)
        cv2.putText(im, f"{lab}{p:.2f}", (int(j * 8 + 7), int(i * 8 + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.putText(im, f"f{fr[b]} view{v} sum{tot:.2f}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1); tiles.append(im)
cv2.imwrite(f"{OUT}/real_overlay.png", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])); print("saved", names)
