"""Evaluate a cleaner checkpoint: page validation, sheets on real maps, frame scores D1-D6 on the benchmark, and (Idea 4b)
whether the cleaned map agrees better with ink labels than the map itself on the other-scroll frames. usage: v2_eval.py TAG"""
import sys, json, torch, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/idea4"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval")
import pages, bench
from cleaner import Cleaner, O, R
from sklearn.metrics import average_precision_score
tag = sys.argv[1]; dev = "cuda"; net = Cleaner(load=False).to(dev); net.load_state_dict(torch.load(f"{O}/cleaner_{tag}.pt")); net.eval(); EPS = 1e-6; out = []; P_ = lambda s="": (out.append(s), print(s, flush=True))
@torch.no_grad()
def f(S):
    with torch.autocast("cuda", dtype=torch.bfloat16): return torch.sigmoid(net(S).float())
@torch.no_grad()
def fbar(S):
    """cleaned map averaged over the 8 dihedral views, mapped back to the input orientation"""
    acc = 0
    for k in range(4):
        for fl in (False, True):
            v = torch.rot90(S, k, (2, 3)); v = v.flip(3) if fl else v; c = f(v); c = c.flip(3) if fl else c; acc = acc + torch.rot90(c, -k, (2, 3))
    return acc / 8
dice = lambda p, t: ((2 * (p * t).sum((1, 2, 3)) + 1e-3) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1e-3))
pv = pages.Pages(dev, "va", realbg=False); torch.manual_seed(1); np.random.seed(1)
P_(f"## Cleaner {tag}: held-out papyrus pages"); P_("| level | Dice cleaned vs clean | Dice input vs clean |"); P_("|---|---|---|")
for L in (0, 0.4, 0.8, 1.2, 1.6, 2.0):
    dc, ds = [], []
    for _ in range(4):
        b = pv.sample(64, L=L, realbg_p=0.0); S = pages.soft_rank(b["P"]); dc.append(dice(f(S), b["clean"]).cpu()); ds.append(dice(S, b["clean"]).cpu())
    P_(f"| {L} | {torch.cat(dc).mean():.3f} | {torch.cat(ds).mean():.3f} |")
# sheet on real maps: rows = S, cleaned
rows = []
for g, n, fr in (("s1", "base128", [3, 12, 20, 27, 36, 45, 52, 60]), ("s1", "e3_noise40", [3, 12, 20, 27, 36, 45, 52, 60]), ("s1", "k1_s0.5", [3, 12, 20, 27, 36, 45, 52, 60]), ("o3", "base", [0, 6, 12, 18, 24, 30, 36, 42]), ("o3", "l3_main_s80", [0, 6, 12, 18, 24, 30, 36, 42])):
    Sx = torch.from_numpy(bench.B(g)["S"][bench.names(g).index(n)][fr].astype(np.float32))[:, None].to(dev); c = fbar(Sx)
    for lab, X in ((f"{g} {n}: map", Sx), ("cleaned", c)):
        r = np.concatenate([np.pad((x[0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8), 2, constant_values=90) for x in X], 1); bar = np.full((20, r.shape[1]), 30, np.uint8); cv2.putText(bar, lab, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1, cv2.LINE_AA); rows += [bar, r]
cv2.imwrite(f"{O}/real_sheet_{tag}.png", np.concatenate(rows, 0))
# frame scores
def score(S):
    acc = dict.fromkeys(["D1", "D2", "D3", "D4", "D5", "D6"], 0)
    for k in range(4):
        for fl in (False, True):
            s = torch.rot90(S, k, (2, 3)); s = s.flip(3) if fl else s; c = f(s); ssum, csum, sc = s.sum((1, 2, 3)), c.sum((1, 2, 3)), (s * c).sum((1, 2, 3))
            d1 = 2 * sc / (ssum + csum + EPS); d2 = sc / (ssum + EPS); m = ((s > 0) | (c > 0.05)).float(); d3 = ((2 * c - 1).abs() * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp(min=1); d4 = c.mean((1, 2, 3))
            gz = torch.Generator(device=dev).manual_seed(0); d5 = 1 - (f((s + 0.3 * torch.randn(s.shape, device=dev, generator=gz)).clamp(0, 1)) - c).abs().mean((1, 2, 3))
            for kk, x in zip(acc, [d1, d2, d3, d4, d5, d2 * d3]): acc[kk] = acc[kk] + x / 8
    return {k: v.cpu().numpy() for k, v in acc.items()}
def run(Sn):
    o = {k: [] for k in ["D1", "D2", "D3", "D4", "D5", "D6"]}
    for i in range(0, len(Sn), 96):
        for k, v in score(torch.from_numpy(Sn[i:i + 96].astype(np.float32)).to(dev)[:, None]).items(): o[k].append(v)
    return {k: np.concatenate(v) for k, v in o.items()}
G = {}
for g in ("s1", "o3"):
    b = bench.B(g); S = b["S"]; n, nf = S.shape[:2]; sc = run((S * b["M"][None]).reshape(-1, 192, 192)); G[g] = {k: v.reshape(n, nf) for k, v in sc.items()}
P_(); P_(f"## Frame scores ({tag}) on the benchmark"); P_(bench.HDR)
for k in G["s1"]: P_(bench.row(f"idea4{tag}_{k}", bench.report(f"idea4{tag}_{k}", {g: G[g][k] for g in G}, note=f"cleaner {tag}")))
# Idea 4b: label AP of the cleaned map vs the map itself, other-scroll frames (labels: 0 unknown, 1 background, 2 ink; 1024 px)
LAB = np.load(f"{R}/outputs/scoring_eval/L3/frame_lab.npy"); b = bench.B("o3"); nm = bench.names("o3")
def ap(x192, lab):
    x = cv2.resize(x192.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_LINEAR); m = lab > 0; return average_precision_score(lab[m] == 2, x[m])
P_(); P_(f"## Idea 4b ({tag}): mean label AP over the 48 other-scroll frames; 'wins' = frames where the cleaned map has higher AP than the map"); P_("Control: 'blurred' = the map smoothed with a Gaussian of 3 px at the 192 px scale, to check that any gain is not just smoothing."); P_("| map | map itself (P) | rank map (S) | blurred P | cleaned | cleaned x S | wins cleaned vs P | wins cleaned vs blurred P |"); P_("|---|---|---|---|---|---|---|---|")
res4b = {}
for n in ("base", "k1_s0.5", "k7_tta", "l3_main_s80", "l3_main_s200", "l3_main_s450", "l3_main_s1200", "l3_half", "l3_noise25"):
    i = nm.index(n); S = torch.from_numpy((b["S"][i] * b["M"]).astype(np.float32))[:, None].to(dev); c = fbar(S)[:, 0].cpu().numpy(); Sn = S[:, 0].cpu().numpy(); Pn = b["P"][i].astype(np.float32)
    a = np.array([[ap(Pn[k], LAB[k]), ap(Sn[k], LAB[k]), ap(c[k], LAB[k]), ap(c[k] * Sn[k], LAB[k]), ap(cv2.GaussianBlur(Pn[k], (0, 0), 3.0), LAB[k])] for k in range(len(LAB))]); res4b[n] = a.tolist()
    P_(f"| {n} | {a[:,0].mean():.4f} | {a[:,1].mean():.4f} | {a[:,4].mean():.4f} | {a[:,2].mean():.4f} | {a[:,3].mean():.4f} | {(a[:,2] > a[:,0]).sum()}/48 | {(a[:,2] > a[:,4]).sum()}/48 |")
json.dump(res4b, open(f"{O}/idea4b_{tag}.json", "w")); open(f"{O}/RESULTS_{tag}.md", "w").write("\n".join(out) + "\n")
