"""Gallery of the highest-scoring patches of an end-to-end trial (ds_scout.py): the scan on the patch and the argus map in each depth order.
usage: ds_scout_gallery.py SAMPLE [SEED=0] [TOP=8] -> outputs/viz/depthscan/scout_<SAMPLE>.png"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/home/lucaswiman/personal/scrollprize"; S = sys.argv[1]; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0; TOP = int(sys.argv[3]) if len(sys.argv) > 3 else 8
rows = [json.loads(l) for l in open(f"{R}/outputs/depthscan/scout_{S}.jsonl")]; o = sorted(range(len(rows)), key=lambda i: -rows[i]["patch"]["best"])[:TOP]; fig, ax = plt.subplots(3, TOP, figsize=(3.1 * TOP, 9.8), facecolor="white")
for c, i in enumerate(o):
    r = rows[i]; m = np.load(f"{R}/data/scout/{S}_patches/p{SEED}_{r['idx']:03d}.npy").astype(np.float32); ct = np.load(f"{R}/data/scout/{S}_patches/p{SEED}_{r['idx']:03d}_ct.npy"); sc = r["patch"]["scores"]
    ax[0, c].imshow(ct, cmap="gray", vmin=0, vmax=200); ax[0, c].set_title(f"patch {r['idx']}: score {r['patch']['best']:+.3f}\ncontrol {r['control']['best']:+.3f}, on sheet {r['on_sheet']:.0%}", fontsize=9)
    for k in (0, 1): ax[1 + k, c].imshow(m[k], cmap="gray", vmin=0, vmax=1); ax[1 + k, c].set_title(f"argus, order {k + 1}: {max(sc[k]['1cm'], sc[k]['1cm_rot']):+.3f}, ink {r['patch']['ink'][k]:.0%}", fontsize=9)
    for a in ax[:, c]: a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"{S}: the {TOP} highest-scoring of {len(rows)} random 1 cm patches (no published surface used). Top: scan on the patch. Below: argus ink map in each depth order.", fontsize=11); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{R}/outputs/viz/depthscan/scout_{S}.png", dpi=62); print("wrote", S)
