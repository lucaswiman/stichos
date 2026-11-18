import sys, json, torch, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/idea4")
import pages, bench, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from cleaner import *
tag = sys.argv[1]; dev = "cuda"; net = Cleaner(load=False).to(dev); net.load_state_dict(torch.load(f"{O}/cleaner_{tag}.pt")); net.eval()
@torch.no_grad()
def f(S):
    with torch.autocast("cuda", dtype=torch.bfloat16): return torch.sigmoid(net(S).float())
def dice(p, t): return ((2 * (p * t).sum((1, 2, 3)) + 1e-3) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1e-3))
# validation
pv = pages.Pages(dev, "va"); torch.manual_seed(1); np.random.seed(1); rows = []
for L in [0, 0.4, 0.8, 1.2, 1.6, 2.0]:
    dc, ds = [], []
    for _ in range(6):
        b = pv.sample(64, L=L); S = pages.soft_rank(b["P"]); c = f(S); dc.append(dice(c, b["clean"]).cpu()); ds.append(dice(S, b["clean"]).cpu())
    rows.append((L, torch.cat(dc).mean().item(), torch.cat(ds).mean().item()))
tb = "| L | Dice f(S) | Dice S | gain |\n|---|---|---|---|\n" + "\n".join(f"| {L} | {a:.3f} | {s:.3f} | {a-s:+.3f} |" for L, a, s in rows); print(tb)
torch.manual_seed(2); np.random.seed(2); fig, ax = plt.subplots(6, 9, figsize=(18, 12))
for j, L in enumerate([0.4, 1.0, 1.6]):
    b = pv.sample(6, L=L); S = pages.soft_rank(b["P"]); c = f(S)
    for i in range(6):
        for k, im in enumerate([S, c, b["clean"]]): ax[i, j * 3 + k].imshow(im[i, 0].cpu(), cmap="gray", vmin=0, vmax=1); ax[i, j * 3 + k].axis("off")
        if i == 0:
            for k, n in enumerate(["S", "f(S)", "clean"]): ax[0, j * 3 + k].set_title(f"L={L} {n}")
plt.tight_layout(); plt.savefig(f"{O}/val_sheet.png", dpi=60); plt.close()
# real sheet
sel = [("s1", "base128", [3, 12, 20, 27, 36, 45, 52, 60]), ("o3", "base", [0, 6, 12, 18, 24, 30, 36, 42])]
fig, ax = plt.subplots(4, 8, figsize=(16, 8))
for r, (g, n, fr) in enumerate(sel):
    Sx = torch.from_numpy(bench.B(g)["S"][bench.names(g).index(n)][fr].astype(np.float32))[:, None].to(dev)
    if g == "o3": Sx = Sx * torch.from_numpy(bench.B(g)["M"][fr]).to(dev)[:, None].float()
    c = f(Sx)
    for i in range(8):
        ax[2 * r, i].imshow(Sx[i, 0].cpu(), cmap="gray", vmin=0, vmax=1); ax[2 * r + 1, i].imshow(c[i, 0].cpu(), cmap="gray", vmin=0, vmax=1); ax[2 * r, i].set_title(f"{g} {n} #{fr[i]} S", fontsize=7); ax[2 * r + 1, i].set_title("f(S)", fontsize=7)
for a in ax.flat: a.axis("off")
plt.tight_layout(); plt.savefig(f"{O}/real_sheet.png", dpi=60); plt.close()
# scores
def views(S):
    for k in range(4):
        r = torch.rot90(S, k, (2, 3)); yield r; yield r.flip(3)
EPS = 1e-6
def score(S):
    """S [N,1,192,192] -> dict of [N] scores averaged over 8 views"""
    acc = {k: 0 for k in ["D1", "D2", "D3", "D4", "D5", "D6"]}
    for v in views(S):
        c = f(v); s = v; ssum, csum, sc = s.sum((1, 2, 3)), c.sum((1, 2, 3)), (s * c).sum((1, 2, 3))
        d1 = 2 * sc / (ssum + csum + EPS); d2 = sc / (ssum + EPS)
        m = ((s > 0) | (c > 0.05)).float(); d3 = ((2 * c - 1).abs() * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp(min=1); d4 = c.mean((1, 2, 3))
        g = torch.Generator(device=dev).manual_seed(0); nz = (s + 0.3 * torch.randn(s.shape, device=dev, generator=g)).clamp(0, 1); d5 = 1 - (f(nz) - c).abs().mean((1, 2, 3))
        for k, x in zip(acc, [d1, d2, d3, d4, d5, d2 * d3]): acc[k] = acc[k] + x / 8
    return {k: v.cpu().numpy() for k, v in acc.items()}
def run(Sn, Mn=None):
    out = {k: [] for k in ["D1", "D2", "D3", "D4", "D5", "D6"]}
    for i in range(0, len(Sn), 64):
        S = torch.from_numpy(Sn[i:i + 64].astype(np.float32)).to(dev)[:, None]
        if Mn is not None: S = S * torch.from_numpy(Mn[i:i + 64]).to(dev)[:, None].float()
        for k, v in score(S).items(): out[k].append(v)
    return {k: np.concatenate(v) for k, v in out.items()}
Sw, _ = bench.windows(); W = run(Sw); res = {k: dict(win=bench.window_auroc(v)) for k, v in W.items()}
G = {}
for g in ["s1", "o3"]:
    b = bench.B(g); S, M = b["S"], b["M"]; n, nf = S.shape[:2]; sc = run(S.reshape(-1, 192, 192), None if g == "s1" else np.tile(M, (n, 1, 1)))
    G[g] = {k: v.reshape(n, nf) for k, v in sc.items()}
for k in W:
    res[k]["metrics"] = bench.report(f"idea4_{k}", {g: G[g][k] for g in G}, note=f"cleaner {tag}")
res["val"] = rows; json.dump(res, open(f"{O}/results_{tag}.json", "w"), default=float, indent=1)
print({k: round(v["win"], 4) for k, v in res.items() if k != "val"}); bench.table(["R192"] + [f"idea4_{k}" for k in W])
