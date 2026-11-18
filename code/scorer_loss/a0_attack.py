"""A0: attack battery against D2 (folds 0-2). others: D2 folds 3,4 (arm a), D2 arm b fold 0. usage: a0_attack.py [--smoke]"""
import sys, json, argparse, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from d3_common import *
from d3_battery import *
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--post_only", action="store_true"); a = ap.parse_args()
P, M, lab, rows = limegs(); torch.manual_seed(0)
att = load_d2("a", (0, 1, 2)); o34 = load_d2("a", (3, 4)); ob = load_d2("b", (0,))
te = lambda arm, folds: [np.load(f"{R}/outputs/scoring_eval/E2/oof_{arm}_te{f}.npy") for f in folds]
Us = {}; Us["att"], _ = unit_U(att, te("a", (0, 1, 2)), P, M, lab); Us["d2_f34"], _ = unit_U(o34, te("a", (3, 4)), P, M, lab)
Us["d2_armb"], _ = unit_U(ob, te("a", (0,)), P, M, lab); print("U", Us, flush=True)
S = make_starts(0, 4 if a.smoke else 20, 2 if a.smoke else 8)
rng = np.random.default_rng(1); posidx = [i for i in range(len(P)) if lab[i] and i not in set(S["pick"])]; poolidx = rng.choice(posidx, 100, replace=False)
pool = np.stack([to192(P[i]) for i in poolidx]).astype(np.float32)
steps = (2, 2, 2, 2) if a.smoke else (50, 50, 100, 200)
tab, fin = run_battery(att, {"d2_f34": o34, "d2_armb": ob}, Us, S, pool, "D2", steps=steps, save=None if a.smoke else f"{OUT}/A0/a0_d2{'_post' if a.post_only else ''}_maps.npz", which=("post",) if a.post_only else ("free", "capped", "eot", "noisy", "post"))
if not a.smoke: json.dump(dict(U=Us, rows=tab), open(f"{OUT}/A0/a0_d2{'_post' if a.post_only else ''}.json", "w"), indent=1)
