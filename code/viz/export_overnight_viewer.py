"""Export data for the interactive viewer of Neon's overnight gallery (2026-11-24).

On the exact locked PHerc. 1447 w058 / w060 crops used by locked_eval.py and h2_causality_controls.py:
  - 16 CT layers (contrast-stretched, half resolution, JPEG), ground truth + certainty mask (one PNG),
  - every model map the gallery shows, recomputing the LetterSeg v1 maps (upright, 90 deg, mirrored) that
    h2_causality_controls.py did not save,
  - AP / AUC of every overlay on the certainty-masked pixels,
  - the published tifxyz surface for each crop, subsampled, in native 8.64 um voxels.

Writes outputs/viz/overnight_viewer/{w058,w060}/*.{jpg,png} and data.json. Not in git (derived from CC BY-NC data).
usage: .venv/bin/python -I code/viz/export_overnight_viewer.py
"""

import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    sys.path.insert(0, str(ROOT / p))

from greek_prior_ink_exp import infer_letterseg_whole_map, inv_dihedral, view_dihedral  # noqa: E402
from locked_eval import CACHE, load_letterseg_suites, load_pherc1447_locked, load_stored_1447_map  # noqa: E402

sys.path.insert(0, str(ROOT / "code/viz"))
from overnight_registry import OVERLAYS  # noqa: E402

OUT = ROOT / "outputs/viz/overnight_viewer"
H2 = ROOT / "outputs/foundation/greek_prior_ink"
MESH = ROOT / "data/pherc1447_mesh"
S96 = 8.64 / 9.6  # 9.6 um map px per native px
MESH_STEP = 12  # one mesh vertex every 12 map px (115 um)


def ls_view(nets, res, prob, k):
    ink_v, *_ = infer_letterseg_whole_map(nets, view_dihedral(prob, k), res=res, stride=256, device="cuda")
    return inv_dihedral(ink_v, k).astype(np.float32)


def metrics(p, ink, mask):
    m = mask & np.isfinite(p)
    return {
        "ap": round(float(average_precision_score(ink[m], p[m])), 4),
        "auc": round(float(roc_auc_score(ink[m], p[m])), 4),
        "bare": round(float(p[m & ~ink].mean()), 4),
    }


def save_gray(path, arr, quality=None):
    im = Image.fromarray(arr)
    if quality is None:
        im.save(path, optimize=True)
    else:
        im.save(path, quality=quality, optimize=True)


def mesh_for_crop(w, crop_box):
    """Vertices (int16 voxels, centred later) and uv of the published surface over the crop, one per MESH_STEP map px."""
    d = MESH / f"{w}_flat"
    x, y, z = [tifffile.imread(d / f"{c}.tif").astype(np.float32) for c in "xyz"]
    sc = json.loads((d / "meta.json").read_text())["scale"][0]
    y0, y1, x0, x1 = crop_box
    rows = np.arange(y0, y1, MESH_STEP, dtype=np.float32)
    cols = np.arange(x0, x1, MESH_STEP, dtype=np.float32)
    if rows[-1] != y1 - 1:
        rows = np.append(rows, y1 - 1)
    if cols[-1] != x1 - 1:
        cols = np.append(cols, x1 - 1)
    mr = ((rows + 0.5) / S96 - 0.5) * sc
    mc = ((cols + 0.5) / S96 - 0.5) * sc
    MR, MC = [a.astype(np.float32) for a in np.meshgrid(mr, mc, indexing="ij")]
    P = np.stack([cv2.remap(a, MC, MR, cv2.INTER_LINEAR, borderValue=0) for a in (x, y, z)], -1)
    # a point is valid only if all four neighbouring mesh points are (bilinear across a hole gives junk)
    valid_src = ((x > 0) & (y > 0) & (z > 0)).astype(np.float32)
    valid = cv2.remap(valid_src, MC, MR, cv2.INTER_LINEAR, borderValue=0) > 0.999
    u = (cols - x0 + 0.5) / (x1 - x0)
    v = (rows - y0 + 0.5) / (y1 - y0)
    return P, valid, u.astype(np.float32), v.astype(np.float32)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def main():
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    suites = load_letterseg_suites(device="cuda")
    res, nets = suites["v1"]
    res5, nets5 = suites["v5"]
    hf = np.load(CACHE / "hf_epoch9_1447.npz")
    rn128 = np.load(CACHE / "scratch_scaled_100pct.npz")
    rn384 = np.load(CACHE / "resunet384_scratch.npz")
    wide_s3 = np.load(ROOT / "outputs/foundation/sft_256_overnight/maps_looped384_wide_full3d_trans16_yarn_calhn_soup3.npz")
    base_s3 = np.load(ROOT / "outputs/foundation/sft_256_overnight/maps_looped384_trans16_yarn_calhn_st556575_soup3.npz")
    other = {"w058": "w060", "w060": "w058"}

    data = {"windings": {}, "mesh_step_px": MESH_STEP, "map_pitch_um": 9.6, "voxel_um": 8.64}
    meshes = {}
    for w in ("w058", "w060"):
        it = load_pherc1447_locked(w)
        ink, mask = it["ink"], it["mask"]
        h, ww = mask.shape
        wd = OUT / w
        wd.mkdir(exist_ok=True)
        print(f"== {w} crop {it['crop_box']} shape {h}x{ww}", flush=True)

        # CT layers: one global stretch per winding over the certainty mask (q0.5 / q99.5 of all 16 layers)
        ct = it["ct"]
        lo, hi = np.quantile(ct[:, mask][:, ::7], [0.005, 0.995])
        for k in range(ct.shape[0]):
            u8 = np.clip((ct[k].astype(np.float32) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
            u8 = cv2.resize(u8, ((ww + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)  # half resolution: 19.2 um
            save_gray(wd / f"ct_{k:02d}.jpg", u8, quality=85)
        # ground truth: 0 outside the certainty mask, 110 bare papyrus, 255 ink
        gt = np.where(mask, np.where(ink, 255, 110), 0).astype(np.uint8)
        save_gray(wd / "gt.png", gt)

        base = {
            "argus": load_stored_1447_map(it, "argus"),
            "argus_tta": load_stored_1447_map(it, "argus256tta"),
            "wide_soup3": wide_s3[f"{w}_f"].astype(np.float32),
            "ens_wide_base": 0.5 * wide_s3[f"{w}_f"].astype(np.float32) + 0.5 * base_s3[f"{w}_f"].astype(np.float32),
            "hf9": hf[f"{w}_sea_fwd"].astype(np.float32),
            "rn128": rn128[f"{w}_fwd"].astype(np.float32),
            "rn384": rn384[f"{w}_fwd"].astype(np.float32),
            "argus_rev": load_stored_1447_map(it, "argus_rev"),
            "hf9_rev": hf[f"{w}_sea_rev"].astype(np.float32),
            "rn384_rev": rn384[f"{w}_rev"].astype(np.float32),
        }
        for k, v in base.items():
            assert v is not None and v.shape == (h, ww), (w, k, None if v is None else v.shape)
        maps = dict(base)
        maps["rn128_blur8"] = cv2.GaussianBlur(np.nan_to_num(base["rn128"]), (0, 0), 8.0)
        maps["rn128_up"] = ls_view(nets, res, base["rn128"], 0)
        maps["rn128_side"] = ls_view(nets, res, base["rn128"], 1)
        maps["rn128_mirror"] = ls_view(nets, res, base["rn128"], 4)
        tta = np.nan_to_num(base["argus_tta"])
        tta_up = ls_view(nets, res, base["argus_tta"], 0)
        maps["tta_up_b50"] = 0.5 * tta + 0.5 * tta_up
        maps["tta_side_b50"] = 0.5 * tta + 0.5 * ls_view(nets, res, base["argus_tta"], 1)
        maps["tta_hf_ens"] = 0.7 * tta + 0.3 * base["hf9"]
        maps["rn384_up"] = ls_view(nets, res, base["rn384"], 0)
        maps["rn384_rev_up"] = ls_view(nets, res, base["rn384_rev"], 0)
        # LetterSeg v5 (noisy-CT prior) overlays + reversed-depth null
        rn128_v5 = ls_view(nets5, res5, base["rn128"], 0)
        maps["rn128_v5_up"] = rn128_v5
        maps["rn128_v5_b50"] = 0.5 * np.nan_to_num(base["rn128"]) + 0.5 * rn128_v5
        maps["rn128_v5_side"] = ls_view(nets5, res5, base["rn128"], 1)
        hf9_v5 = ls_view(nets5, res5, base["hf9"], 0)
        maps["hf9_v5_b50"] = 0.5 * np.nan_to_num(base["hf9"]) + 0.5 * hf9_v5
        tta_v5 = ls_view(nets5, res5, base["argus_tta"], 0)
        maps["tta_v5_up"] = tta_v5
        maps["tta_v5_b50"] = 0.5 * tta + 0.5 * tta_v5
        maps["rn384_rev_v5_up"] = ls_view(nets5, res5, base["rn384_rev"], 0)
        src = other[w]
        for tag, fn in (("st_raw", "raw_conf_selftrain"), ("st_greek", "greek_prior_selftrain"), ("st_rev", "rev_null_control")):
            fp = H2 / f"{src}_to_{w}_{fn}_prob.npy"
            a = np.load(fp).astype(np.float32)
            assert a.shape == (h, ww), (fp, a.shape)
            maps[tag] = a

        assert set(maps) == {o["id"] for o in OVERLAYS}, set(maps) ^ {o["id"] for o in OVERLAYS}
        met = {}
        for k, p in maps.items():
            met[k] = metrics(p, ink, mask)
            u8 = np.clip(np.nan_to_num(p, nan=0.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            save_gray(wd / f"m_{k}.jpg", u8, quality=90)
            print(f"  {k:14s} AP {met[k]['ap']:.3f}  AUC {met[k]['auc']:.3f}  bare {met[k]['bare']:.3f}  range [{np.nanmin(p):.2f}, {np.nanmax(p):.2f}]", flush=True)

        P, valid, u, v = mesh_for_crop(w, it["crop_box"])
        meshes[w] = (P, valid, u, v)
        ys, xs = np.nonzero(mask)
        data["windings"][w] = {
            "crop_box_96": [int(c) for c in it["crop_box"]],
            "size": [int(ww), int(h)],
            "ink_prevalence": round(float(ink[mask].mean()), 4),
            "mask_px": int(mask.sum()),
            "ct_stretch": [float(lo), float(hi)],
            "metrics": met,
            "mask_median_yx": [int(np.median(ys)), int(np.median(xs))],
        }

    # shared origin for both surfaces: centre of their joint bounding box (native voxels)
    allP = np.concatenate([m[0][m[1]] for m in meshes.values()])
    centre = (allP.min(0) + allP.max(0)) / 2.0
    for w, (P, valid, u, v) in meshes.items():
        Q = np.where(valid[..., None], np.round(P - centre), 0).astype(np.int16)
        data["windings"][w]["mesh"] = {
            "rows": int(P.shape[0]),
            "cols": int(P.shape[1]),
            "xyz_i16": b64(Q),
            "valid_u8": b64(valid.astype(np.uint8)),
            "u_f32": b64(u),
            "v_f32": b64(v),
        }
    data["mesh_centre_vox"] = [round(float(c), 1) for c in centre]
    data["mesh_extent_vox"] = [round(float(c), 1) for c in (allP.max(0) - allP.min(0))]
    (OUT / "data.json").write_text(json.dumps(data))
    print("wrote", OUT / "data.json", flush=True)


if __name__ == "__main__":
    main()
