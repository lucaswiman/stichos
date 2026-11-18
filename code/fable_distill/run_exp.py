"""usage: run_exp.py PHASE WORKER NWORKERS    PHASE: inner | main    Results in outputs/fable_distill/res/*.json|npz (skips finished jobs)."""
import sys, os, json, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/fable_distill")
from ftlib import *
RES = f"{OD}/res"; os.makedirs(RES, exist_ok=True)
CK = (50, 100, 150, 200); LRS = (1e-4, 3e-5); NBP, NBL = 8, 16
def split_groups(d, frac, seed):
    g = np.unique(d["group"]); r = np.random.default_rng(seed); hold = set(r.permutation(g)[:int(round(frac * len(g)))]); return np.array([x in hold for x in d["group"]])
def sub(d, m): return {k: v[m] for k, v in d.items() if isinstance(v, np.ndarray)}
def inner(H):
    tr_sets = [s for s in SETS if s != H]; tr = []; va = []
    for s in tr_sets:
        d = pairs(s); m = split_groups(d, 0.25, 0); tr.append(sub(d, ~m)); va.append(sub(d, m))
    Ptr = cat_pairs(tr); V = {k: np.concatenate([v[k] for v in va]) for k in ("XA", "XB", "t", "truth")}
    out = {"n_train": len(Ptr["t"]), "n_val": len(V["t"]), "base": metrics(predict_pairs(load_d2(), V), V), "runs": {}}
    for lr in LRS:
        def hook(st, f, m, lr=lr):
            if f != 4: return
        # evaluate ensembles at checkpoints: finetune folds sequentially, so collect per-fold logits at each ckpt
        acc = {}
        def hook(st, f, m, acc=acc):
            acc.setdefault(st, []).append((logits_batch([m], V["XA"]) - logits_batch([m], V["XB"])))
        finetune(Ptr, lr, max(CK), 0, ckpts=CK, hook=hook, nb_pairs=NBP, nb_lg=NBL)
        for st in CK:
            diff = np.mean(acc[st], 0); out["runs"][f"{lr}_{st}"] = metrics(diff, V)
        print("inner", H, lr, {st: round(out["runs"][f"{lr}_{st}"]["tau"], 3) for st in CK}, flush=True)
    best = max(out["runs"], key=lambda k: out["runs"][k]["tau"]); out["best"] = best; json.dump(out, open(f"{RES}/inner_{H}.json", "w"), indent=1)
def cfg(H):
    b = json.load(open(f"{RES}/inner_{H}.json"))["best"]; lr, st = b.split("_"); return float(lr), int(st)
def lc(H, n, seed):   # train on the other two sets (n pairs subsample or all), eval on H
    lr, st = cfg(H); Ptr = cat_pairs([pairs(s) for s in SETS if s != H]); N = len(Ptr["t"])
    if n < N:
        i = np.random.default_rng(100 + seed).permutation(N)[:n]; Ptr = {k: v[i] for k, v in Ptr.items()}
    d = pairs(H); ms = finetune(Ptr, lr, st, seed, nb_pairs=NBP, nb_lg=NBL)
    np.savez(f"{RES}/lc_{H}_{n if n < N else 'all'}_{seed}.npz", diff=predict_pairs(ms, d), lr=lr, steps=st, n=min(n, N))
def cv(S, k):   # within-set 4-fold by frame group; config from inner ALL
    lr, st = cfg("ALL"); d = pairs(S); g = np.unique(d["group"]); fold = {x: i % 4 for i, x in enumerate(np.random.default_rng(0).permutation(g))}
    fa = np.array([fold[x] for x in d["group"]]); te = fa == k
    ms = finetune(sub(d, ~te), lr, st, 0, nb_pairs=NBP, nb_lg=NBL); np.savez(f"{RES}/cv_{S}_{k}.npz", diff=predict_pairs(ms, sub(d, te)), idx=np.where(te)[0])
def jobs(phase):
    if phase == "inner": return [(f"inner_{H}.json", lambda H=H: inner(H)) for H in ["E3", "T2", "L3", "ALL"]]
    J = []
    for H in SETS:
        N = sum(len(pairs(s)["t"]) for s in SETS if s != H)
        for n in (25, 50, 100, N):
            for sd in range(3): J.append((f"lc_{H}_{n if n < N else 'all'}_{sd}.npz", lambda H=H, n=n, sd=sd: lc(H, n, sd)))
    for S in SETS:
        for k in range(4): J.append((f"cv_{S}_{k}.npz", lambda S=S, k=k: cv(S, k)))
    return J
if __name__ == "__main__":
    ph, w, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    # inner ALL needs ALL pooled: handled by SETS-minus-H generalisation below
    for i, (fn, fun) in enumerate(jobs(ph)):
        if i % nw != w or os.path.exists(f"{RES}/{fn}"): continue
        fun(); print("done", fn, flush=True)
