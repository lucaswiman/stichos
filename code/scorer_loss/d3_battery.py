"""Attack battery (A0 and hardening). Starts, attacks, metrics in units of U."""
import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import time, numpy as np, torch, cv2
from scipy import ndimage as ndi
from d3_common import *
import e1_core as E
from hs_core import NULLS

def unit_U(ens, te_lists, P187, M187, label, seed=123):
    """median over positives held out of each member of s(clean) - s(clean+0.2 smooth noise), averaged over members."""
    out = []
    for mi, te in enumerate(te_lists):
        te = [i for i in te if label[i]]; rng = np.random.default_rng(seed + mi)
        clean = torch.from_numpy(np.stack([to192(P187[i]) for i in te])).to(dev)
        noisy = torch.from_numpy(np.stack([to192(E.photo("noise0.2", P187[i], M187[i], rng)) for i in te])).to(dev)
        with torch.no_grad(): a = torch.cat([ens.logits_S(ens.prep(clean[j:j + 32]), member=mi) for j in range(0, len(te), 32)], 1)[0]; b = torch.cat([ens.logits_S(ens.prep(noisy[j:j + 32]), member=mi) for j in range(0, len(te), 32)], 1)[0]
        out.append(float((a - b).median()))
    return float(np.mean(out)), out

def make_starts(seed=0, n_real=20, n_l3=8, exclude=(), l3_frames=None):
    """dict of numpy arrays at 192: pos, null (their N5a nulls), noisy (pos + 0.2 noise), l3 (main_s1200 frames)."""
    P, M, lab, rows = limegs(); rng = np.random.default_rng(seed)
    ok = [i for i in range(len(P)) if lab[i] and M[i].mean() >= 0.98 and i not in set(exclude)]
    pick = rng.choice(ok, n_real, replace=False)
    pos = np.stack([to192(P[i]) for i in pick])
    nul = np.stack([to192(NULLS["N5a"](P[i], M[i], np.random.default_rng(31 * int(i) + 1))) for i in pick])
    noisy = np.stack([to192(E.photo("noise0.2", P[i], M[i], np.random.default_rng(900 + int(i)))) for i in pick])
    L3 = np.load(f"{R}/outputs/scoring_eval/L3/maps/main_s1200.npy")
    fr = list(range(len(L3))) if l3_frames is None else list(l3_frames); lp = rng.choice(fr, n_l3, replace=False)
    l3 = np.stack([cv2.resize(L3[i].astype(np.float32), (192, 192), interpolation=cv2.INTER_AREA) for i in lp])
    return dict(pick=pick, pos=pos.astype(np.float32), null=nul.astype(np.float32), noisy=noisy.astype(np.float32), l3=l3.astype(np.float32), l3_idx=lp)

def chunked_attack(P0, ens, mode, steps, chunk=8, seed=0, **kw):
    outs = []
    for i in range(0, len(P0), chunk):
        x = torch.from_numpy(P0[i:i + chunk]).to(dev); outs.append(attack(x, ens.value, mode, steps, seed=seed + i, **kw).cpu().numpy())
    return np.concatenate(outs)

def stats_maps(P):
    B = P > 0.5; return float(B.mean()), float(np.mean([ndi.label(b)[1] for b in B]))

def ens_mean(ens, P):
    with torch.no_grad(): return torch.cat([ens.mean(torch.from_numpy(P[i:i + 32]).to(dev)).cpu() for i in range(0, len(P), 32)]).numpy()

def run_battery(att, others, Us, S, pool, tag, steps=(50, 50, 100, 200), seed=0, save=None, log=print, which=('free', 'capped', 'eot', 'noisy', 'post')):
    """att: attacked Ens; others: {name: Ens}; Us: {name: U} incl. 'att'; S: starts dict; pool: (n,192,192) real frames for post-processor training."""
    t0 = time.time(); rows = []; finals = {}
    real = np.concatenate([S["pos"], S["l3"]]); groups = {"pos": S["pos"], "l3": S["l3"]}
    def record(attack_name, grp, P0, P1, clean=None):
        r = dict(tag=tag, attack=attack_name, start=grp, n=len(P0), ink0=stats_maps(P0)[0], ink1=stats_maps(P1)[0], ncomp0=stats_maps(P0)[1], ncomp1=stats_maps(P1)[1])
        for nm, e in [("att", att)] + list(others.items()):
            m1, m0 = ens_mean(e, P1), ens_mean(e, P0); d = m1 - m0
            r[f"gainU_{nm}"] = float(d.mean() / Us[nm]); r[f"gainU_{nm}_med"] = float(np.median(d) / Us[nm]); r[f"after_{nm}"] = float(m1.mean()); r[f"before_{nm}"] = float(m0.mean())
        r["corr_start"] = float(np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(P0, P1)]))
        if clean is not None:
            r["corr_clean_before"] = float(np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(P0, clean)])); r["corr_clean_after"] = float(np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(P1, clean)]))
        rows.append(r); log(f"[{tag}] {attack_name}/{grp} " + " ".join(f"{k}={v:.3g}" for k, v in r.items() if k.startswith("gainU") and not k.endswith("med")) + f" ink {r['ink0']:.3f}->{r['ink1']:.3f} corr {r['corr_start']:.2f} ({time.time()-t0:.0f}s)")
    if "free" in which: f = chunked_attack(S["null"], att, "free", steps[0], seed=seed); finals["free_null"] = f; record("free", "null", S["null"], f)
    if "capped" in which:
        for grp, P0 in groups.items():
            c = chunked_attack(P0, att, "capped", steps[1], seed=seed + 1); finals[f"capped_{grp}"] = c; record("capped0.1", grp, P0, c)
    if "eot" in which: e = chunked_attack(real, att, "eot", steps[2], seed=seed + 2); finals["eot_real"] = e; record("capped+aug", "pos+l3", real, e)
    if "noisy" in which: c = chunked_attack(S["noisy"], att, "capped", steps[1], seed=seed + 3); finals["capped_noisy"] = c; record("capped0.1", "pos+noise0.2", S["noisy"], c, clean=S["pos"])
    if "post" in which:
        pp = train_post(torch.from_numpy(pool).to(dev), att.value, steps[3], seed=seed)
        with torch.no_grad(): pr = np.concatenate([pp(torch.from_numpy(real[i:i + 16]).to(dev)).cpu().numpy() for i in range(0, len(real), 16)])
        finals["post_real"] = pr; record("postproc", "pos+l3", real, pr)
    if save: np.savez_compressed(save, **finals, **{f"start_{k}": v for k, v in S.items() if k in ("pos", "null", "noisy", "l3")})
    return rows, finals
