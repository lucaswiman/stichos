"""Carry label-free tracing updates across regions (after the Fable agent's note outputs/fable_suggestions/gradient_ideas_fable.md, 2026-11-19).
Each region's refreshed-tracing run (a2_adapt.py --loss ls --lslab 1, no labels) changed the 35,073 adapted weights by an update u_r.
For each target region k this writes weight files that use ONLY the other regions' updates:
  others_mean_<k>.pt        start + mean of the other regions' updates, as they are
  others_df{03,06,10}_<k>.pt start + s x (unit vector of that mean restricted to the depth-fusion layer, 7,425 weights), s = 0.3 / 0.6 / 1.0
  others_top2_<k>.pt        start + 0.6 x unit(mean of the two other regions whose depth-fusion update agrees best with the rest), label-free choice
  df_only_<r>.pt / rest_only_<r>.pt   region r's own update split into its depth-fusion part and everything else
usage: xreg_build.py   (prints update sizes and the agreement table)"""
import torch, numpy as np, json
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"; X = f"{S}/xreg"
base_all = torch.load(f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt", map_location="cpu", weights_only=True)["model"]
REG = {"r1": ("A2", "foldA"), "r2": ("A2_r2", "foldA"), "r7": ("A2_r7", "foldA"), "r3": ("A2_r3", "foldB"), "r4": ("A2_r4", "foldB"), "r6": ("A2_r6", "foldB")}
SD = {r: torch.load(f"{S}/{a}/ls_s0_online_{t}/step100.pt", map_location="cpu") for r, (a, t) in REG.items()}; keys = list(SD["r1"].keys()); base = {k: base_all[k].float() for k in keys}; DF = [k for k in keys if k.startswith("depth_fusion.")]
U = {r: {k: sd[k].float() - base[k] for k in keys} for r, sd in SD.items()}; vec = lambda u, ks: torch.cat([u[k].flatten() for k in ks]); cos = lambda a, b: float(a @ b / (a.norm() * b.norm() + 1e-12))
print("update size (norm): " + ", ".join(f"{r} all {float(vec(U[r], keys).norm()):.2f} / depth fusion {float(vec(U[r], DF).norm()):.2f}" for r in REG))
print("cosine between regions' depth-fusion updates:"); [print(" ", r, " ".join(f"{cos(vec(U[r], DF), vec(U[q], DF)):+.2f}" for q in REG)) for r in REG]
def save(name, upd, scale=1.0, ks=None): torch.save({k: base[k] + (scale * upd[k] if (ks is None or k in ks) else 0) for k in keys}, f"{X}/{name}.pt")
mean = lambda rs: {k: torch.stack([U[r][k] for r in rs]).mean(0) for k in keys}; out = {}
for k_ in list(REG) + ["all"]:
    others = [r for r in REG if r != k_]; m = mean(others); n = float(vec(m, DF).norm()); save(f"others_mean_{k_}", m)
    for s, tag in ((0.3, "03"), (0.6, "06"), (1.0, "10")): save(f"others_df{tag}_{k_}", m, s / n, DF)
    ag = {r: cos(vec(U[r], DF), vec(mean([q for q in others if q != r]), DF)) for r in others}; top2 = sorted(ag, key=ag.get, reverse=True)[:2]; m2 = mean(top2); save(f"others_top2_{k_}", m2, 0.6 / float(vec(m2, DF).norm()), DF)
    out[k_] = dict(agreement=ag, top2=top2, mean_df_norm=n); print(f"target {k_}: agreement of each other region with the rest: " + ", ".join(f"{r} {a:+.2f}" for r, a in ag.items()) + f" | two most agreeing: {top2} | size of the mean update (depth fusion) {n:.2f}")
for r in REG: save(f"df_only_{r}", U[r], 1.0, DF); save(f"rest_only_{r}", U[r], 1.0, [k for k in keys if k not in DF])
json.dump(out, open(f"{X}/agreement.json", "w"), indent=1)
