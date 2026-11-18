"""E5 label-free tuning driver (pre-registered design). Stages A,B,C; truth computed only after the pick (Stage C)."""
import os, sys, json, subprocess, numpy as np, glob, shutil
R = "/home/lucaswiman/personal/scrollprize"; E4 = f"{R}/outputs/scoring_eval/E4"; O = f"{R}/outputs/scoring_eval/E5"
for d in ("maps", "scores", "truth", "log"): os.makedirs(f"{O}/{d}", exist_ok=True)
PY = [f"{R}/.venv/bin/python", "-I"]; env = {**os.environ, "E4_DIR": O}
def sh(args): print(">>", " ".join(args), flush=True); subprocess.run(PY + args, check=True, env=env, cwd=R)
def link(n):
    for sub, ext in (("maps", "png"), ("scores", "json"), ("truth", "json")):
        s, d = f"{E4}/{sub}/{n}.{ext}", f"{O}/{sub}/{n}.{ext}"
        if os.path.exists(s) and not os.path.exists(d): shutil.copy(s, d)
def infer(names): sh([f"{R}/code/scoring_eval/e4_infer.py", "--outdir", f"{O}/maps"] + names)
def score(): sh([f"{R}/code/scoring_eval/e4_score.py"])
def d2(n, b): return float(np.mean([r[f"D2_{b}"] for r in json.load(open(f"{O}/scores/{n}.json"))["n"]]))
gname = lambda g: "base256" if g == 1.0 else ("k4_g%s" % g if g in (0.6, 0.8, 1.25, 1.6) else f"custom:gain={g}")
for n in ("base256", "base128", "k4_g0.6", "k4_g0.8", "k4_g1.25", "k4_g1.6"): link(n)
gains = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.6]
infer([gname(g) for g in (0.3, 0.4, 0.5)]); score()
def curve(): return {g: (d2(gname(g), "0.0"), d2(gname(g), "5.12")) for g in gains}
c = curve(); gs = max(c, key=lambda g: c[g][0])
if gs == 0.3: infer([gname(0.2)]); score(); gains = [0.2] + gains; c = curve(); gs = max(c, key=lambda g: c[g][0])
gss = max(c, key=lambda g: c[g][1])
json.dump(dict(curve={str(g): v for g, v in c.items()}, g_star=gs, g_star2=gss), open(f"{O}/stageA.json", "w"), indent=1); print("STAGE A", c, "g*", gs, "g**", gss, flush=True)
a = f"custom:gain={gs},stride=128"; b = f"custom:gain={gs},stride=128,scale=0.84"; names = [a, b]
if gss != gs: names.append(f"custom:gain={gss},stride=128")
infer(names); score()
s128 = ["base128"] + names; m0 = {n: d2(n, "0.0") for n in s128}; m5 = {n: d2(n, "5.12") for n in s128}
pick0 = max(m0, key=m0.get); pick5 = max(m5, key=m5.get)
json.dump(dict(stageB=names, d2_0=m0, d2_5=m5, pick0=pick0, pick5=pick5), open(f"{O}/stageC_pick.json", "w"), indent=1); print("PICK", pick0, pick5, flush=True)
sh([f"{R}/code/scoring_eval/e4_truth.py"])   # truth only now
open(f"{O}/log/done", "w").write("ok")
