"""Re-create (read-only) the display frames the wide-T / wide-C classifier probes used (code/llm_labels_hr/cls_sliding.py) and save them."""
import sys, json, numpy as np
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/llm_labels_hr")
import hrlib, lunalib as L, luna_run as R
OUT = "/home/lucaswiman/personal/scrollprize/outputs/hs_v2/probe_inputs"
for run in ("probe_wideT_rot-35_nogrid", "probe_wideC_nogrid"):
    od = hrlib.OUT / "runs" / run; rec = json.loads((od / "responses.jsonl").read_text().splitlines()[0])
    L.REGIONS_FILE = rec["regions"]; L.DISPLAY = rec["display"]; R.ANGLE = rec.get("angle"); R.NOGRID = True
    r = {x["name"]: x for x in L.regions()}[rec["name"]]; r["lr_pitch_um"] = 9
    P = R.prepare(r, L.thresholds(), None, 0, None, rec.get("deskew", False))
    img = (P["disp"] * P["vd"]).astype(np.float32); H, W = img.shape; px_per_lr = H / P["p"].shape[0]
    np.savez_compressed(f"{OUT}/{run}.npz", img=img, vd=P["vd"], px_per_lr=px_per_lr)
    print(run, img.shape, px_per_lr, "letter ~200-400 LR px ->", 200 * px_per_lr, 400 * px_per_lr, "display px")
