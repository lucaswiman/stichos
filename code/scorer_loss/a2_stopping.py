"""Label-free stopping for the adaptation runs: which step would a scorer pick, and what label AP does that give?
For every run, each candidate selector is computed on the frames of the half the adaptation did NOT train on (unlabelled data can
always be held out for this), at steps 0/10/25/50/100. Rule: take the step with the highest selector value if it beats step 0, else step 0.
Outcome: label AP change on that untouched half at the picked step (and at fixed step 100, and the best possible step).
Selectors: Idea 5 (the loss itself for the i5 runs, so circular there), the Idea 5 controls with other frozen backbones (independent of
the i5 loss), the current scorer, and V (the hardened scorer of the earlier loss experiments, stored values)."""
import sys, os, json, glob, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages, holdout as Ho
R = pages.R; A2 = f"{R}/outputs/scorer_loss/A2" + ("_" + os.environ["A2_REGION"] if os.environ.get("A2_REGION") else ""); dev = torch.device("cuda"); ST = [0, 10, 25, 50, 100]
FR = {"HOLD": [(y, x) for y in range(0, 2049, 512) for x in (1536, 2048)], "ADAPT": [(y, x) for y in range(0, 2049, 512) for x in (0, 512)]}
SEL = {"Idea 5 (letter backbone)": Ho.idea5_fn("idea5_linear"), "Idea 5 control, ImageNet backbone": Ho.idea5_fn("idea5_linear_imagenet"), "Idea 5 control, untrained backbone": Ho.idea5_fn("idea5_linear_random"), "current scorer": Ho.arm_fn("R192")}
def frames(P, half):
    P = torch.from_numpy(P).to(dev); fr = torch.stack([P[y:y + 1024, x:x + 1024] for y, x in FR[half]])[:, None]; return pages.soft_rank(F.interpolate(fr, size=192, mode="area"))[:, 0].cpu().numpy()
runs = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{A2}/*/eval.json")); runs = [r for r in runs if r != "none" and all(os.path.exists(f"{A2}/{r}/map{k:03d}.npy") for k in ST[1:])]
e0 = json.load(open(f"{A2}/none/eval.json"))["0"]; P0 = np.load(f"{A2}/none/map000.npy").astype(np.float32); res = {}
for r in runs:
    half = "ADAPT" if r.endswith("R") else "HOLD"; e = json.load(open(f"{A2}/{r}/eval.json")); ap = [e0[half]["AP"]] + [e[str(k)][half]["AP"] for k in ST[1:]]
    S = [frames(P0, half)] + [frames(np.load(f"{A2}/{r}/map{k:03d}.npy").astype(np.float32), half) for k in ST[1:]]
    sel = {n: [float(fn(s).mean()) for s in S] for n, fn in SEL.items()}; sel["V (hardened scorer, stored)"] = [e0[half]["V"]] + [e[str(k)][half]["V"] for k in ST[1:]]
    res[r] = dict(half=half, ap=ap, sel=sel)
json.dump(res, open(f"{A2}/stopping.json", "w"), indent=1)
def pick(v): b = int(np.argmax(v[1:])) + 1; return b if v[b] > v[0] else 0
groups = {"Idea 5 gradient + coarse agreement": [r for r in runs if r.startswith("i5_s") and r.endswith("_cons")], "same, halves swapped": [r for r in runs if r.endswith("_consR")], "Idea 5 gradient, no regulariser": [r for r in runs if r in ("i5_s0", "i5_s1", "i5_s2", "i5_s3")],
          "pseudo-labels": [r for r in runs if r.startswith("pl_s")], "all other runs (earlier losses, controls, nulls)": [r for r in runs if not (r.startswith("i5_s") and (r.endswith("_cons") or r.endswith("_consR") or r in ("i5_s0", "i5_s1", "i5_s2", "i5_s3"))) and not r.startswith("pl_s")]}
out = []; P_ = lambda s="": (out.append(s), print(s))
P_("Mean label-AP change on the untouched half at the step each selector picks; in brackets: runs where the pick loses more than 0.01 AP / runs.")
P_("| runs | fixed step 100 | best possible step | " + " | ".join(list(SEL) + ["V (hardened scorer, stored)"]) + " |"); P_("|---|---|---|" + "---|" * (len(SEL) + 1))
for g, rs in groups.items():
    if not rs: continue
    cells = []
    for n in list(SEL) + ["V (hardened scorer, stored)"]:
        d = [res[r]["ap"][pick(res[r]["sel"][n])] - res[r]["ap"][0] for r in rs]; cells.append(f"{np.mean(d):+.3f} ({sum(x < -0.01 for x in d)}/{len(rs)})")
    f100 = [res[r]["ap"][4] - res[r]["ap"][0] for r in rs]; best = [max(res[r]["ap"]) - res[r]["ap"][0] for r in rs]
    P_(f"| {g} ({len(rs)}) | {np.mean(f100):+.3f} ({sum(x < -0.01 for x in f100)}/{len(rs)}) | {np.mean(best):+.3f} | " + " | ".join(cells) + " |")
P_(); P_("Picked step per run (label AP change at that step):"); P_("| run | untouched-half AP at 0/10/25/50/100 | " + " | ".join(list(SEL) + ["V"]) + " |"); P_("|---|---|" + "---|" * (len(SEL) + 1))
for r in runs:
    if r.startswith("i5") or r.startswith("pl"):
        P_(f"| {r} | " + " / ".join(f"{x:.3f}" for x in res[r]["ap"]) + " | " + " | ".join(f"{ST[pick(res[r]['sel'][n])]} ({res[r]['ap'][pick(res[r]['sel'][n])] - res[r]['ap'][0]:+.3f})" for n in list(SEL) + ["V (hardened scorer, stored)"]) + " |")
open(f"{A2}/stopping.md", "w").write("\n".join(out) + "\n")
