"""LetterSeg letter outputs for the overnight viewer (2026-11-24): which letter LetterSeg v1 names at each place, and its letter centres.

LetterSeg (code/letters_truth/letterseg.py) outputs ink strokes, a class map (24 Greek letters + none, 1/4 resolution) and a
letter-centre heat map; "a letter = a centre peak + its class + the ink pixels around it". h2_causality_controls.py kept only
the ink output. For each run below this re-runs LetterSeg (same call as greek_prior_ink_exp.infer_letterseg_whole_map), maps
every output back to the original frame, and writes per winding:
  l_{run}_cls.png  argmax letter (0..23) at 1/4 resolution        l_{run}_let.png  1 - P(none) at 1/4 resolution
  m_{run}.jpg      LetterSeg ink, for runs the first export did not write
and letters.json: centre peaks (71-cell non-max window, centre > 0.03, as orientation_criterion) with the letter that holds the
largest share of class x ink mass in the 41 x 41-cell window, the runner-up, and the ground-truth ink density around the centre.
Ground truth is used only to score the centres, never as model input except in the "gt_up" reference run.
usage: .venv/bin/python -I code/viz/export_overnight_letters.py   (after export_overnight_viewer.py)
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

from greek_prior_ink_exp import infer_letterseg_whole_map, inv_dihedral, view_dihedral  # noqa: E402
from locked_eval import CACHE, load_letterseg_suites, load_pherc1447_locked, load_stored_1447_map  # noqa: E402

sys.path.insert(0, str(ROOT / "code/viz"))
from overnight_registry import LETTER_RUNS  # noqa: E402

OUT = ROOT / "outputs/viz/overnight_viewer"
LET = list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ")
WIN = 128  # +-128 map px (2.5 mm box, about one letter) around a centre for the ground-truth ink density


@torch.inference_mode()
def run_letters(nets, res, prob, k, h, w):
    ink_v, _let_v, ctr4, cls4, ink4 = infer_letterseg_whole_map(nets, view_dihedral(prob, k), res=res, stride=256, device="cuda")
    ink = inv_dihedral(ink_v, k).astype(np.float32)
    ctr = inv_dihedral(ctr4.cpu().numpy(), k)
    cls = inv_dihedral(cls4.permute(1, 2, 0).cpu().numpy(), k)  # (h4, w4, 24)
    ink4 = inv_dihedral(ink4.cpu().numpy(), k)
    H4, W4 = math.ceil(h / 4), math.ceil(w / 4)
    ctr, cls, ink4 = ctr[:H4, :W4], cls[:H4, :W4], ink4[:H4, :W4]
    return ink, np.ascontiguousarray(ctr), np.ascontiguousarray(cls), np.ascontiguousarray(ink4)


def peaks(ctr, cls, ink4, gt_ink, mask):
    t = torch.from_numpy(ctr)[None, None]
    pk = ((t == F.max_pool2d(t, 71, 1, 35)) & (t > 0.03))[0, 0].numpy()
    ys, xs = np.nonzero(pk)
    order = np.argsort(-ctr[ys, xs])
    h4, w4 = ctr.shape
    H, W = mask.shape
    out = []
    for i in order:
        cy, cx = int(ys[i]), int(xs[i])
        a, b, c, d = max(0, cy - 20), min(h4, cy + 21), max(0, cx - 20), min(w4, cx + 21)
        sc = (cls[a:b, c:d] * ink4[a:b, c:d, None]).sum((0, 1))
        tot = float(sc.sum()) + 1e-8
        top = np.argsort(-sc)[:2]
        x, y = cx * 4 + 2, cy * 4 + 2
        ya, yb, xa, xb = max(0, y - WIN), min(H, y + WIN + 1), max(0, x - WIN), min(W, x + WIN + 1)
        mk = float(mask[ya:yb, xa:xb].mean())
        dens = float(gt_ink[ya:yb, xa:xb][mask[ya:yb, xa:xb]].mean()) if mk > 0 else -1.0
        out.append([x, y, int(top[0]), round(float(ctr[cy, cx]), 3), round(float(sc[top[0]]) / tot, 3), int(top[1]), round(float(sc[top[1]]) / tot, 3),
                    round(mk, 2), round(dens, 3)])
    return out


def main():
    torch.set_float32_matmul_precision("high")
    suites = load_letterseg_suites(device="cuda")
    hf_rn128 = np.load(CACHE / "scratch_scaled_100pct.npz")
    hf_rn384 = np.load(CACHE / "resunet384_scratch.npz")
    letters = {"classes": LET, "window_px": WIN, "runs": {r["id"]: r for r in LETTER_RUNS}, "windings": {}}
    for wn in ("w058", "w060"):
        it = load_pherc1447_locked(wn)
        ink_gt, mask = it["ink"], it["mask"]
        h, w = mask.shape
        base = {
            "rn128": hf_rn128[f"{wn}_fwd"].astype(np.float32),
            "rn384": hf_rn384[f"{wn}_fwd"].astype(np.float32),
            "rn384_rev": hf_rn384[f"{wn}_rev"].astype(np.float32),
            "argus_tta": load_stored_1447_map(it, "argus256tta"),
            "gt": ink_gt.astype(np.float32),
        }
        wd = OUT / wn
        letters["windings"][wn] = {}
        for r in LETTER_RUNS:
            run, src, k = r["id"], r["input"], r["k"]
            res_r, nets_r = suites[r.get("suite", "v1")]
            ink_name = f"m_{r['ink']}" if r["ink"] else None
            ink, ctr, cls, ink4 = run_letters(nets_r, res_r, base[src], k, h, w)
            let = cls.sum(-1)
            Image.fromarray(cls.argmax(-1).astype(np.uint8)).save(wd / f"l_{run}_cls.png", optimize=True)
            Image.fromarray(np.clip(let * 255 + 0.5, 0, 255).astype(np.uint8)).save(wd / f"l_{run}_let.png", optimize=True)
            if ink_name is None:
                ink_name = f"m_ls_{run}"
                Image.fromarray(np.clip(ink * 255 + 0.5, 0, 255).astype(np.uint8)).save(wd / f"{ink_name}.jpg", quality=90, optimize=True)
            pk = peaks(ctr, cls, ink4, ink_gt, mask)
            inside = [p for p in pk if p[7] >= 0.5]
            summ = {}
            for thr in (0.1, 0.2, 0.3):
                sel = [p for p in inside if p[3] >= thr]
                summ[str(thr)] = {"n": len(sel), "ink_density": round(float(np.mean([p[8] for p in sel])), 3) if sel else None}
            letters["windings"][wn][run] = {"ink": ink_name, "peaks": pk, "summary": summ}
            print(f"{wn} {run:13s} peaks {len(pk):4d} inside {len(inside):4d} | " +
                  " | ".join(f"ctr>={t}: n={s['n']} dens={s['ink_density']}" for t, s in summ.items()), flush=True)
        letters["windings"][wn]["prevalence"] = round(float(ink_gt[mask].mean()), 4)
    (OUT / "letters.json").write_text(json.dumps(letters, ensure_ascii=False, separators=(",", ":")))
    print("wrote", OUT / "letters.json")


if __name__ == "__main__":
    main()
