import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/idea2")
import torch; from det import *
name = sys.argv[1]; dev = "cuda"; torch.manual_seed(1); np.random.seed(1)
pg = pages.Pages(dev, "va"); net = Det(load=False).to(dev); net.load_state_dict(torch.load(f"{OUT}/{name}.pt")); net.eval()
rows = ["| L | precision | recall | class-agnostic recall | #true | #det |", "|---|---|---|---|---|---|"]
for L in [0, .4, .8, 1.2, 1.6]:
    tp = nd = nt = ag = 0
    for _ in range(6):
        S, let = batch(pg, 48, dev, L=L, bgfrac=0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): pr = torch.sigmoid(net(S).float())
        pk = peaks(pr, 0.3); let = let.cpu().numpy()
        for b in range(48):
            gt = let[b][let[b][:, 4] >= 0]; nt += len(gt); nd += len(pk[b]); used = np.zeros(len(gt), bool); used2 = np.zeros(len(gt), bool)
            for c, i, j, p in sorted(pk[b].tolist(), key=lambda r: -r[3]):
                x, y = j * 8 + 4, i * 8 + 4; d = np.hypot(gt[:, 0] - x, gt[:, 1] - y)
                ok = (d <= 16) & ~used & (gt[:, 4] == c)
                if ok.any(): k = np.where(ok)[0][np.argmin(d[ok])]; used[k] = True
                ok2 = (d <= 16) & ~used2
                if ok2.any(): k = np.where(ok2)[0][np.argmin(d[ok2])]; used2[k] = True
            tp += used.sum(); ag += used2.sum()
    rows.append(f"| {L} | {tp/max(nd,1):.3f} | {tp/max(nt,1):.3f} | {ag/max(nt,1):.3f} | {nt} | {nd} |")
print("\n".join(rows)); open(f"{OUT}/val_{name}.md", "w").write("\n".join(rows) + "\n")
