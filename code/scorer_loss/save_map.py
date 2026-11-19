"""Save the ink map of one Scroll 1 region under given adapted weights. usage: A2_REGION=rK save_map.py NAME=PATH [NAME=PATH ...]
-> outputs/scorer_loss/maps/<region>_<name>.npy (float16, 3072 x 3072). PATH = a stepNNN.pt of any region's adaptation run."""
import sys, os, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import *
reg = REG or "r1"; os.makedirs(f"{OUT}/maps", exist_ok=True); ct, ink, sup, canon, pub = load_data(); v = to_vol(ct); model, tp = load_model(train=False)
for a in sys.argv[1:]:
    name, path = a.split("=", 1); f = f"{OUT}/maps/{reg}_{name}.npy"
    if os.path.exists(f) or not os.path.exists(path): print("skip", f); continue
    sd = torch.load(path, map_location="cpu"); [p.data.copy_(sd[n].to(p.device)) for n, p in tp]; np.save(f, full_map(model, v).astype(np.float16)); print("saved", f, flush=True)
