import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a3_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
runs = ["i5cons_s0", "i5cons_s1", "i5cons_s2", "i5cons_s3", "i5_s0", "i5_s1", "pl_s0", "pl_s1", "i5cons_null_s0"]; M = {}
for r in runs:
    p = f"{A3}/{r}/metrics.json"
    if os.path.exists(p): M[r] = json.load(open(p))
rows = ["| run | HOLD AP 0 | 10 | 25 | 50 | 100 | HOLD improved @100 /24 | ADAPT AP 0 | ADAPT AP 100 | dHOLD 0814 | dHOLD 0841 | dHOLD 0009B | ink frac 0 -> 100 |", "|" + "---|" * 13]
for r, m in M.items():
    e = {x["step"]: x for x in m["eval"]}; f = lambda k, s: f"{e[s][k]:.3f}"; d = lambda s: f"{e[100]['hold_'+s]-e[0]['hold_'+s]:+.3f}"
    rows.append(f"| {r} | " + " | ".join(f("hold", s) for s in (0, 10, 25, 50, 100)) + f" | {e[100]['hold_improved']} | {f('adapt',0)} | {f('adapt',100)} | {d('0814')} | {d('0841')} | {d('0009B')} | {e[0]['ink']:.3f} -> {e[100]['ink']:.3f} |")
open(f"{A3}/table.md", "w").write("\n".join(rows)); print("\n".join(rows))
# contact sheet
sel = [i for s in ("0814", "0841", "0009B") for i in [j for j in HOLD if SCROLL[j] == s][:2]]
cols = [("labels", None), ("source", f"{A3}/map_src.npy"), ("i5cons s0 @100", f"{A3}/i5cons_s0/map100.npy"), ("pl s0 @100", f"{A3}/pl_s0/map100.npy")]
fig, ax = plt.subplots(len(sel), 4, figsize=(12, 3 * len(sel)))
mp = {c: (np.load(p, mmap_mode="r") if p and os.path.exists(p) else None) for c, p in cols}
for r, i in enumerate(sel):
    for c, (t, _) in enumerate(cols):
        a = ax[r, c]; a.axis("off")
        if c == 0: a.imshow(np.where(LAB[i] == 2, 1.0, np.where(LAB[i] == 1, 0.35, 0.0)), cmap="gray", vmin=0, vmax=1)
        elif mp[t] is not None: a.imshow(np.asarray(mp[t][i], dtype=np.float32), cmap="gray", vmin=0, vmax=1)
        if r == 0: a.set_title(t)
        if c == 0: a.text(5, 60, f"{SCROLL[i]} #{i}", color="r", fontsize=8)
plt.tight_layout(); plt.savefig(f"{A3}/sheet.png", dpi=70)
