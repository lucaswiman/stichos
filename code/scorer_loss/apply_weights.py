"""Run the starting model and any adapted weights on one Scroll 1 region and score the maps against the dense reference.
usage: A2_REGION=rK apply_weights.py NAME=PATH [NAME=PATH ...]     (PATH = a stepNNN.pt of any region's run; several paths joined by '+' are
averaged as separate runs). Env APPLY_TAG (with A2_CKPT): results for another starting model go to apply/<region><tag>.json. Appends to outputs/scorer_loss/apply/<region>.json: {name: {all, left, right, n, runs:[...]}} with 'start' first."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
import dense_lib as DL
reg = REG or "r1"; os.makedirs(f"{OUT}/apply", exist_ok=True); fn = f"{OUT}/apply/{reg}{os.environ.get('APPLY_TAG', '')}.json"; res = json.load(open(fn)) if os.path.exists(fn) else {}
ct, ink, sup, canon, pub = load_data(); v = to_vol(ct); model, tp = load_model(train=False); base = {n: p.detach().clone() for n, p in tp}; ref = DL.Ref(reg)
def run(sd):
    for n, p in tp: p.data.copy_(base[n] if sd is None else sd[n].to(p.device))
    d = ref(full_map(model, v).astype(np.float32)); return {k: d[k] for k in ("all", "left", "right", "n")}
if "start" not in res: res["start"] = run(None); json.dump(res, open(fn, "w"), indent=1)
print(reg, "start agreement %.3f (valid tiles %d)" % (res["start"]["all"], res["start"]["n"]), flush=True)
for a in sys.argv[1:]:
    name, paths = a.split("=", 1)
    if name in res: continue
    rr = [run(torch.load(p, map_location="cpu")) for p in paths.split("+") if os.path.exists(p)]
    if not rr: print("missing", name); continue
    res[name] = dict(all=float(np.mean([r["all"] for r in rr])), left=float(np.nanmean([r["left"] for r in rr])), right=float(np.nanmean([r["right"] for r in rr])), runs=[r["all"] for r in rr]); json.dump(res, open(fn, "w"), indent=1)
    print(reg, name, "change %+.3f" % (res[name]["all"] - res["start"]["all"]), "per run", " ".join("%+.3f" % (x - res["start"]["all"]) for x in res[name]["runs"]), flush=True)
