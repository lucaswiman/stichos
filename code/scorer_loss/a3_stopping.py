"""Label-free stopping on the other-scroll adaptation runs (A3): each selector is computed on the 24 HOLD frames (unlabelled use)
at steps 0/10/25/50/100; it picks the step with the highest mean value if that beats step 0. Outcome: mean label AP of the HOLD frames."""
import sys, json, glob, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages, holdout as Ho
R = pages.R; A3 = f"{R}/outputs/scorer_loss/A3"; L3O = f"{R}/outputs/scoring_eval/L3"; dev = torch.device("cuda"); ST = [0, 10, 25, 50, 100]
FR = json.load(open(f"{L3O}/frames.json")); VAL = np.load(f"{L3O}/frame_valid.npy"); IDX = [sum(1 for g in FR[:i] if g["seg"] == f["seg"]) for i, f in enumerate(FR)]; HOLD = [i for i in range(48) if IDX[i] % 2 == 1]
SEL = {"Idea 5": Ho.idea5_fn("idea5_linear"), "Idea 5 control, ImageNet backbone": Ho.idea5_fn("idea5_linear_imagenet"), "current scorer": Ho.arm_fn("R192")}
M = torch.from_numpy(VAL[HOLD]).to(dev)[:, None].float(); M192 = F.interpolate(M, size=192, mode="area") > 0.5
def S(P): return pages.soft_rank(F.interpolate(torch.from_numpy(P[HOLD].astype(np.float32)).to(dev)[:, None], size=192, mode="area"), M192)[:, 0].cpu().numpy()
out = []; P_ = lambda s="": (out.append(s), print(s)); res = {}
for d in sorted(glob.glob(f"{A3}/*/metrics.json")):
    r = os.path.basename(os.path.dirname(d)); ev = json.load(open(d))["eval"]; ap = []
    for k in ST:
        e = [x for x in ev if x["step"] == k][0]; ap.append(float(e["hold"]))
    sel = {n: [float(fn(S(np.load(f"{A3}/{r}/map{k:03d}.npy"))).mean()) for k in ST] for n, fn in SEL.items()}; res[r] = dict(ap=ap, sel=sel)
def pick(v): b = int(np.argmax(v[1:])) + 1; return b if v[b] > v[0] else 0
P_("| run | HOLD label AP at 0/10/25/50/100 | " + " | ".join(f"picked by {n}" for n in SEL) + " |"); P_("|---|---|" + "---|" * len(SEL))
for r, v in res.items(): P_(f"| {r} | " + " / ".join(f"{x:.3f}" for x in v["ap"]) + " | " + " | ".join(f"step {ST[pick(v['sel'][n])]} ({v['ap'][pick(v['sel'][n])] - v['ap'][0]:+.3f})" for n in SEL) + " |")
P_()
for g, rs in (("Idea 5 gradient + coarse agreement", [r for r in res if r.startswith("i5cons_s")]), ("Idea 5 gradient alone", [r for r in res if r.startswith("i5_s")]), ("pseudo-labels", [r for r in res if r.startswith("pl_")]), ("scrambled-input control", [r for r in res if "null" in r])):
    if rs: P_(f"{g} ({len(rs)}): fixed step 100 {np.mean([res[r]['ap'][4] - res[r]['ap'][0] for r in rs]):+.3f}; best possible {np.mean([max(res[r]['ap']) - res[r]['ap'][0] for r in rs]):+.3f}; " + "; ".join(f"picked by {n} {np.mean([res[r]['ap'][pick(res[r]['sel'][n])] - res[r]['ap'][0] for r in rs]):+.3f}" for n in SEL))
json.dump(res, open(f"{A3}/stopping.json", "w"), indent=1); open(f"{A3}/stopping.md", "w").write("\n".join(out) + "\n")
