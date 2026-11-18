"""Hardening of L or V against attacks on itself. usage: d3_harden.py --ens L|V --tag Lnj --other_tag Vnj --out Lnjh [--rounds 2] [--smoke]
r0 battery on the A0 starts; per round: mine (attacks on training starts) -> fine-tune 600 steps (mined = quarter of batch) -> battery (A0 starts after round 1, FRESH starts after the last round = G6)."""
import sys, json, argparse, subprocess, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from d3_common import *
from d3_battery import *
ap = argparse.ArgumentParser(); ap.add_argument("--ens", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--other_tag", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
kind = a.ens; ok = "V" if kind == "L" else "L"; n_att = 3 if kind == "L" else 2; n_oth = 2 if kind == "L" else 3; sm = a.smoke
Pn, Mn, LAB, rows = limegs(); ap_ = json.load(open(f"{D3}/l3_ap.json")); TR = [f for f, s in enumerate(ap_["seg"]) if s in ap_["train_segs"]]
Zd = np.load(f"{D3}/d3_data.npz", allow_pickle=True); pid = Zd["pid"]; steps = (2, 2, 2, 2) if sm else (50, 50, 100, 200)
def load(k, tag): return load_ens(k, [f"{D3}/{tag}_{i}.pt" for i in range(3 if k == "L" else 2)])
other = load(ok, a.other_tag); sp_o = json.load(open(f"{D3}/split_{ok}.json")); sp_a = json.load(open(f"{D3}/split_{kind}.json"))
U_o, _ = unit_U(other, sp_o, Pn, Mn, LAB); res = dict(rounds=[]); cur = a.tag; mined_files = []; mined_picks = []
A0S = make_starts(0, 4 if sm else 20, 2 if sm else 8); poolidx = np.random.default_rng(1).choice([i for i in range(len(Pn)) if LAB[i] and i not in set(A0S["pick"])], 100, replace=False)
pool = np.stack([to192(Pn[i]) for i in poolidx]).astype(np.float32)
def battery(tag, S, label):
    att = load(kind, tag); U_a, _ = unit_U(att, sp_a, Pn, Mn, LAB); r, fin = run_battery(att, {ok: other}, {"att": U_a, ok: U_o}, S, pool, label, steps=steps, seed=7, save=None if sm else f"{D3}/battery_{a.out}_{label}.npz")
    # free attacks from nulls vs 10th percentile of real positives (G6 third clause) on both ensembles
    with torch.no_grad():
        realv = [ens_mean(e, np.stack([to192(Pn[i]) for i in range(len(Pn)) if LAB[i]][:200]).astype(np.float32)) for e in (att, other)]
    fn = fin["free_null"]; g6 = dict(U=U_a, p10_real=[float(np.percentile(x, 10)) for x in realv], free_null_after=[float(ens_mean(e, fn).mean()) for e in (att, other)], free_null_max=[float(ens_mean(e, fn).max()) for e in (att, other)])
    res["rounds"].append(dict(label=label, tag=tag, rows=r, g6=g6)); json.dump(res, open(f"{D3}/harden_{a.out}{'_smoke' if sm else ''}.json", "w"), indent=1, default=float)
battery(cur, A0S, "r0")
for r in range(1, a.rounds + 1):
    att = load(kind, cur); Sm = make_starts(100 + r, 4 if sm else 60, 2 if sm else 20, exclude=list(A0S["pick"]) + mined_picks, l3_frames=TR); mined_picks += [int(x) for x in Sm["pick"]]
    nul40 = Sm["null"][:40]; realm = np.concatenate([Sm["pos"], Sm["l3"]]); pidx = list(pid[Sm["pick"]]) + [-1] * len(Sm["l3"])
    f = chunked_attack(nul40, att, "free", steps[0], chunk=16, seed=r); c = chunked_attack(realm, att, "capped", steps[1], chunk=16, seed=r + 10)
    e = chunked_attack(realm[::2], att, "eot", steps[2], chunk=16, seed=r + 20)
    pp = train_post(torch.from_numpy(pool).to(dev), att.value, steps[3], seed=r)
    with torch.no_grad(): po = np.concatenate([pp(torch.from_numpy(realm[i:i + 16]).to(dev)).cpu().numpy() for i in range(0, len(realm), 16)])
    PSm = []; abs_ = []; prs = []; T0 = 1000 + 10 * r
    def addm(P): PSm.append(P.astype(np.float16)); return len(PSm) - 1
    for i in range(len(nul40)): abs_.append((addm(f[i]), 0., 1., pid[Sm["pick"][i]], T0, -1))
    for nm, arr, idxs in (("capped", c, range(len(realm))), ("eot", e, range(0, len(realm), 2)), ("post", po, range(len(realm)))):
        for j, i in enumerate(idxs): prs.append((addm(realm[i]), addm(arr[j]), 0.9, 1., pidx[i], T0 + 1 + ["capped", "eot", "post"].index(nm), -1, -1))
    new = dict(PS=np.stack(PSm), abs=np.array(abs_, np.float64), pairs=np.array(prs, np.float64)); mined_files.append(new)
    allm = dict(PS=np.concatenate([m["PS"] for m in mined_files]), abs=np.concatenate([m["abs"] if i == 0 else m["abs"] + np.array([sum(len(q["PS"]) for q in mined_files[:i]), 0, 0, 0, 0, 0]) for i, m in enumerate(mined_files)]),
                pairs=np.concatenate([m["pairs"] if i == 0 else m["pairs"] + np.array([sum(len(q["PS"]) for q in mined_files[:i])] * 2 + [0] * 6) for i, m in enumerate(mined_files)]))
    mf = f"{D3}/mined_{a.out}_r{r}.npz"; np.savez(mf, **allm); newtag = f"{a.out}_r{r}"
    cmd = [sys.executable, "-u", "-I", f"{R}/code/scorer_loss/d3_train.py", "--ens", kind, "--tag", newtag, "--init", cur, "--mined", mf, "--steps", "2" if sm else "600", "--lr", "3e-4"] + (["--smoke"] if sm else [])
    print("fine-tune", " ".join(cmd[-8:]), flush=True); subprocess.run(cmd, check=True)
    cur = newtag
    if r < a.rounds: battery(cur, A0S, f"r{r}")
    else: battery(cur, make_starts(900, 4 if sm else 20, 2 if sm else 8, exclude=list(A0S["pick"]) + mined_picks, l3_frames=[f for f in range(48) if f not in TR]), "G6_fresh")
res["final_tag"] = cur; json.dump(res, open(f"{D3}/harden_{a.out}{'_smoke' if sm else ''}.json", "w"), indent=1, default=float); print("done", cur)
