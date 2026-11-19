"""Is diffuse ink assignment worse by labels? Candidate measures of 'diffuseness', tested as map scores on the benchmark and the 53 held-out
adaptation checkpoints (higher score = less diffuse):
  haze        = -mean(4 P (1-P))            share of undecided probability (contrast-dependent: 0 for a black/white map, 1 for flat 0.5)
  gini        = Gini coefficient of P       how unequally the ink probability is spread over pixels
  stroke band = share of the rank map's spectral energy at stroke/letter scale (periods 16-96 px at 52.5 um/px, i.e. 0.8-5 mm)
  -fine band  = minus the share at periods < 16 px (speckle, weave)
  -coarse band= minus the share at periods > 96 px (haze, large blobs)"""
import sys, os, json, glob, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import bench, pages, holdout as Ho
from scipy.stats import spearmanr
R = pages.R; dev = torch.device("cuda")
fy = torch.fft.fftfreq(192, d=1.0)[:, None]; fx = torch.fft.rfftfreq(192, d=1.0)[None]; RAD = (torch.sqrt(fy ** 2 + fx ** 2) * 192).to(dev)   # cycles per frame
W = torch.outer(torch.hann_window(192), torch.hann_window(192)).to(dev)
def bands(S):
    x = torch.as_tensor(S, dtype=torch.float32, device=dev); x = (x - x.mean((-2, -1), keepdim=True)) * W; p = torch.fft.rfft2(x).abs() ** 2; tot = (p * (RAD >= 1)).sum((-2, -1)).clamp(min=1e-9)
    return ((p * ((RAD >= 2) & (RAD <= 12))).sum((-2, -1)) / tot).cpu().numpy(), ((p * (RAD > 12)).sum((-2, -1)) / tot).cpu().numpy(), ((p * ((RAD >= 1) & (RAD < 2))).sum((-2, -1)) / tot).cpu().numpy()
def gini(P):
    x = np.sort(P.reshape(len(P), -1).astype(np.float64), 1); n = x.shape[1]; return ((2 * np.arange(1, n + 1) - n - 1) * x).sum(1) / (n * x.sum(1).clip(1e-9))
def measures(P, S):
    b, hi, lo = bands(S); return {"haze (negated)": -(4 * P * (1 - P)).mean((-2, -1)), "gini": gini(P), "stroke band": b, "fine band (negated)": -hi, "coarse band (negated)": -lo}
sc = {}
for g in ("s1", "o3"):
    b = bench.B(g); n, k = b["P"].shape[:2]; m = measures(b["P"].reshape(-1, 192, 192).astype(np.float32), b["S"].reshape(-1, 192, 192).astype(np.float32))
    for key, v in m.items(): sc.setdefault(key, {})[g] = v.reshape(n, k)
for key, d in sc.items(): bench.report("diffuseness: " + key, d)
print(); n1 = bench.names("s1"); n3 = bench.names("o3")
print("values (mean over frames):  haze | gini | stroke band | fine band | coarse band")
for g, nm, names in (("s1", n1, ["base128", "k4_g0.6", "k4_g1.6", "k1_s0.5", "e3_noise40", "k3a_rev"]), ("o3", n3, ["base", "k1_s0.5", "l3_main_s30", "l3_main_s200", "l3_main_s1200"])):
    for x in names:
        i = nm.index(x); print(f"  {g} {x:16s} AP {np.nanmean(bench.B(g)['AP'][i]):.3f} | " + " | ".join(f"{abs(sc[k][g][i].mean()):.3f}" for k in sc))
# held-out adaptation checkpoints (HOLD frames of region 1)
A2 = f"{R}/outputs/scorer_loss/A2"; FR = [(y, x) for y in range(0, 2049, 512) for x in (1536, 2048)]; key, ap, M = [], [], {}
for d in sorted(glob.glob(f"{A2}/*/eval.json")):
    a = os.path.basename(os.path.dirname(d)); e = json.load(open(d))
    for k in sorted((k for k in e if k.isdigit()), key=int):
        f = f"{A2}/{a}/map{int(k):03d}.npy"
        if not os.path.exists(f) or (k == "0" and a != "none") or a.startswith("i5") or a.endswith("R"): continue
        P = torch.from_numpy(np.load(f).astype(np.float32)).to(dev); fr = F.interpolate(torch.stack([P[y:y + 1024, x:x + 1024] for y, x in FR])[:, None], size=192, mode="area"); m = measures(fr[:, 0].cpu().numpy(), pages.soft_rank(fr)[:, 0].cpu().numpy())
        for kk, v in m.items(): M.setdefault(kk, []).append(float(v.mean()))
        key.append((a, int(k))); ap.append(e[k]["HOLD"]["AP"])
ap = np.array(ap); print(); print(f"held-out adaptation checkpoints ({len(ap)}): Spearman with label AP | AP change at picked step | runs losing > 0.01")
for kk, v in M.items(): rho, sel, orc, bad = Ho.a2_stats(np.array(v), ap, key); print(f"  {kk:24s} {rho:+.3f} | {sel:+.3f} | {bad}")
