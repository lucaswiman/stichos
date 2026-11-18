"""Contact sheet of HOLD frames per arm (V-selected checkpoints) and J3 judge tiles. usage: a2_sheets.py [--cut_j3]"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import d3_tiles as T
R = "/home/lucaswiman/personal/scrollprize"; A2 = f"{R}/outputs/scorer_loss/A2"; OUT = f"{R}/outputs/scorer_loss"
S = json.load(open(f"{A2}/a2_summary.json"))["sel"]
arms = [a for a in ["none", "d3_s0", "d3_s1", "d3_null_s0", "post_s0", "pl_s0", "ent_s0", "oracle_s0", "d2raw_s0"] if a in S]
def pm(a): return np.load(f"{A2}/none/map000.npy" if a == "none" else f"{A2}/{a}/map{int(S[a]):03d}.npy").astype(np.float32) if (a != "none" or os.path.exists(f"{A2}/none/map000.npy")) else np.load(f"{A2}/none/map0.npy").astype(np.float32)
maps = {a: pm(a) for a in arms}; P0 = f"{OUT}/pilot"; canon = cv2.resize(cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
pub = np.load(f"{P0}/p3_map_villa9_fwd.npy").astype(np.float32); ct = np.load(f"{P0}/s1_ds4_16pl.npy", mmap_mode="r"); lab = np.load(f"{P0}/s1_ds4_lab.npz"); ink, sup = lab["ink"], lab["sup"]
def stretch(x): lo, hi = np.percentile(x, [1, 99.5]); return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
FR = [(0, 1536), (1024, 2048), (2048, 1536)]; cell = 256; cols = ["CT plane 8", "labels"] + ["canonical 2um", "public 9um"] + [a + (f" (step {S[a]})" if a != "none" else " (source)") for a in arms]
rows = []
for (y, x) in FR:
    sl = (slice(y, y + 1024), slice(x, x + 1024)); cs = [stretch(np.asarray(ct[sl[0], sl[1], 8]).astype(np.float32))]
    lb = np.zeros((1024, 1024), np.uint8); lb[sup[sl] > 0] = 90; lb[ink[sl] > 0] = 255; cs.append(lb); cs += [stretch(canon[sl]), stretch(pub[sl])] + [stretch(maps[a][sl]) for a in arms]
    rows.append(np.hstack([cv2.resize(c, (cell, cell), interpolation=cv2.INTER_AREA) for c in cs]))
hdr = np.full((28, cell * len(cols)), 255, np.uint8)
for i, c in enumerate(cols): cv2.putText(hdr, c[:30], (i * cell + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 0, 1)
cv2.imwrite(f"{A2}/contact_sheet.png", np.vstack([hdr] + rows)); print("contact sheet", len(cols), "columns")
if "--cut_j3" in sys.argv:
    HOLD_F = [(y, x) for y in range(0, 2049, 512) for x in (1536, 2048)]; ADAPT_F = [(0, 0), (512, 512), (1024, 0), (1536, 512), (2048, 0), (1024, 512)]
    FRS = [("HOLD", f) for f in HOLD_F] + [("ADAPT", f) for f in ADAPT_F]; comps = []
    for a in ("d3_s0", "d3_null_s0", "post_s0", "pl_s0", "ent_s0", "oracle_s0"):
        if a in S: comps.append((a, "none", a)) 
    if "d3_s0" in S and "pl_s0" in S: comps.append(("d3_s0", "pl_s0", "d3_vs_pl"))
    items = []; skipped = []
    for a, b, name in comps:
        if np.array_equal(maps[a], maps[b]): skipped.append(name); continue
        for half, (y, x) in FRS:
            items.append(dict(set=f"J3:{name}", A=maps[a][y:y + 1024, x:x + 1024], B=maps[b][y:y + 1024, x:x + 1024], half=half, y=y, x=x, A_arm=a, B_arm=b, A_step=S[a], B_step=S[b]))
    key = T.cut_round("r2_pairs", items, T.NOTE_P, seed=21); json.dump(dict(skipped_identical=skipped, n=len(items)), open(f"{OUT}/pairs_key/r2_pairs/meta.json", "w")); print("J3 tiles", len(items), "skipped", skipped)
