"""POST arm (CT-blind control): residual post-processor (section 2) trained 100 steps with the D3 loss on source maps of ADAPT. usage: a2_post.py [--smoke]"""
import sys, json, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
smoke = "--smoke" in sys.argv; steps = 2 if smoke else 100; od = f"{A2}/post_s0" + ("_smoke" if smoke else ""); import os; os.makedirs(od, exist_ok=True)
rng = np.random.default_rng(0); trng = torch.Generator(device="cuda"); trng.manual_seed(1000); torch.manual_seed(0)
ct, ink, sup, canon, pub = load_data(); v = to_vol(ct[:, :HALF].copy()); model, tp = load_model(train=False)
Psrc = torch.from_numpy(full_map(model, v)).cuda(); del model
L = load_ens("L", [f"{D3}/L{i}.pt" for i in range(3)]); net = PostNet().to(dev); opt = torch.optim.Adam(net.parameters(), 3e-4); log = []; t0 = time.time()
for step in range(1, steps + 1):
    fy, fx, ph = frame_plan(rng); Ps = Psrc[fy:fy + 1024, fx:fx + 1024]; P = net(Ps[None])[0]
    g = rand_aff(1, smin=0.85, smax=1.0, shift=0.08, g=trng); Pa = affine(P[None, None], **g)[:, 0]
    bad = bool(invalid_frames(F.adaptive_avg_pool2d(Pa[None], 192)[0])[0])
    loss = P.mean() * 0 if bad else -L.value(Pa)[0] + 10 * F.relu((P.mean() - Ps.mean()).abs() - 0.05) ** 2
    opt.zero_grad(); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)); opt.step(); log.append(dict(step=step, loss=float(loss.detach()), gnorm=gn, meanP=float(P.mean()), bad=bad))
    if step % 5 == 0: print(step, f"loss {float(loss.detach()):+.3f} meanP {float(P.mean()):.3f} {time.time()-t0:.0f}s", flush=True)
    if step in ((10, 25, 50, 100) if not smoke else (1, 2)): torch.save(net.state_dict(), f"{od}/step{step:03d}.pt")
json.dump(dict(log=log, secs=time.time() - t0), open(f"{od}/train.json", "w"), indent=1)
