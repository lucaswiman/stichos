import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/idea2")
import sys, time, torch; from det import *
steps = int(sys.argv[1]); name = sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 48
import os; LR = float(os.environ.get("LRS", "1")); dev = "cuda"; torch.manual_seed(0); np.random.seed(0); pg = pages.Pages(dev, "tr"); net = Det().to(dev).train()
opt = torch.optim.AdamW([dict(params=net.backbone_params(), lr=1e-4 * LR), dict(params=net.head_params(), lr=3e-4 * LR)], weight_decay=1e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4 * LR, 3e-4 * LR], total_steps=steps, pct_start=0.1); t0 = time.time(); ema = None
for it in range(steps):
    S, let = batch(pg, B, dev); T, _, _ = targets(let)
    with torch.autocast("cuda", dtype=torch.bfloat16): lg = net(S)
    loss = focal(lg, T); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    if it % 100 == 0 or it == steps - 1: print(f"{it} loss {loss.item():.3f} ema {ema:.3f} t {time.time()-t0:.0f}s", flush=True)
torch.save(net.state_dict(), f"{OUT}/{name}.pt"); print("done", time.time() - t0, "final_ema", ema)
