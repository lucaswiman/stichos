"""Locked, self-hashed zero-shot evaluation & Hypothesis (2) refereeing benchmark.

Evaluates all models on the exact same pixels across:
  - PHerc0841 (48 studio tiles, seed=99): fwd AP/AUC + reversed-depth AUC
  - PHerc1447_w058 (certainty mask): fwd AP/AUC + reversed-depth AUC + seam + bare/ink prob + LetterSeg refereeing
  - PHerc1447_w060 (certainty mask): fwd AP/AUC + reversed-depth AUC + seam + bare/ink prob + LetterSeg refereeing

Includes:
  1. argus-v3 zero-shot reference row (exact same pixels on 0841, w058, w060)
  2. Public stored baselines on PHerc1447 (tequila, ink9um, argus256tta)
  3. Studio 74,250-update long-schedule scratch ResUNet baseline (hf-epoch-9) zero-shot on PHerc1447 ONLY
     (excluded from PHerc0841 because hf-epoch-9 trained on PHerc0841)
  4. Our key ResUNet checkpoints (128px & 384px, scratch & pretrained)
  5. Ensemble check vs argus-v3 (Gate G4: does combining our ResUNet with argus-v3 beat argus-v3 alone?)
  6. Hypothesis (2) LetterSeg refereeing benchmark (v1, v3_long, and v4 when available):
     measures fwd-vs-rev separation and rank correlation with unseen ground-truth AP/AUC.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw", "code/scorer_loss", "code/scoring_eval"):
    sys.path.insert(0, str(ROOT / p))

import letterseg as LSM
import pages as PG
from a1447_lib import shuf
from letterseg_v4 import LetterSegV4
from plane_scale_train import write_json
from repro_seamless_eval import infer_seamless, seam_ratio
from resunet_384_wholeletter import OUT as OUT384, ResUNet384Seg, infer_seamless_384
from resunet_pretrain_and_scale import OUT as GATE_DIR, ResUNetHybridSeg
from wide_dense_adapt import load_supervised_studio_tiles

OUT = ROOT / "outputs/foundation/locked_eval"
CACHE = OUT / "cache"
HF_EPOCH9_DIR = ROOT / "data/studio-training-data/donor-studio-resunet-scratch-20260926/hf-epoch-9"


def script_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0)))


def logit_np(p):
    p = np.clip(p.astype(np.float32), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def load_pherc1447_locked(w):
    """Exact load_pherc1447_winding crop, also returning crop origin (y0, x0) for pixel-exact stored-map alignment."""
    d = ROOT / f"data/pherc1447_ymn_{w}"
    ct = np.load(d / "ct96.npy", mmap_mode="r")
    lb = np.load(d / "lab96.npy", mmap_mode="r")
    msk_png = np.array(Image.open(ROOT / f"data/pherc1447_labels/{w}_mask.png"))
    if msk_png.ndim == 3:
        msk_png = msk_png[..., 0]
    h, ww = ct.shape[:2]
    msk96 = cv2.resize((msk_png > 127).astype(np.uint8), (ww, h), interpolation=cv2.INTER_NEAREST) > 0
    ys, xs = np.nonzero(msk96)
    pad = 48
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(ww, int(xs.max()) + pad)
    ct_crop = np.ascontiguousarray(np.asarray(ct[y0:y1, x0:x1], dtype=np.uint8).transpose(2, 0, 1))
    ink_crop = np.asarray(lb[y0:y1, x0:x1] > 0.5, dtype=bool)
    msk_crop = np.asarray(msk96[y0:y1, x0:x1], dtype=bool)
    sub = ct_crop[:, ::4, ::4].astype(np.float32)
    q10, q90 = np.quantile(sub, [0.10, 0.90])
    iqr = max(float(q90 - q10), 15.0)
    return {
        "name": f"PHerc1447_{w}",
        "w": w,
        "ct": ct_crop,
        "ink": ink_crop,
        "mask": msk_crop,
        "q10": float(q10),
        "iqr": iqr,
        "crop_box": (y0, y1, x0, x1),
        "full_shape": (h, ww),
    }


def load_stored_1447_map(w_item, map_name):
    """Align a stored data/pherc1447_ymn_{w}/maps/{map_name}.npy onto exact w_item crop coordinates."""
    d = ROOT / f"data/pherc1447_ymn_{w_item['w']}/maps"
    fp = d / f"{map_name}.npy"
    if not fp.exists():
        return None
    cj = json.loads((d / "crop.json").read_text())
    my0, mx0 = cj.get("origin", (0, 0))
    m_arr = np.load(fp).astype(np.float32)
    full_h, full_w = w_item["full_shape"]
    full = np.full((full_h, full_w), np.nan, dtype=np.float32)
    hh = min(m_arr.shape[0], full_h - my0)
    ww = min(m_arr.shape[1], full_w - mx0)
    full[my0 : my0 + hh, mx0 : mx0 + ww] = m_arr[:hh, :ww]
    y0, y1, x0, x1 = w_item["crop_box"]
    return full[y0:y1, x0:x1].copy()


@torch.inference_mode()
def run_argus_0841(eval_841, device="cuda"):
    """Exact argus-v3 inference on the 48 PHerc0841 studio tiles (fwd + rev, 8x TTA & 1x), cached to disk."""
    cache_fp = CACHE / "argus_0841_maps.npz"
    if cache_fp.exists():
        z = np.load(cache_fp)
        return z["fwd_tta"], z["rev_tta"], z["fwd_1x"], z["rev_1x"]

    os.environ["A2_CKPT"] = str(ROOT / "models/argus-v3/argus-v3.pth")
    import a2_common as AC
    import teacher_model

    model, _ = AC.load_model(train=False)
    t_sz = 256
    wv = np.hanning(t_sz + 2)[1:-1]
    hw = torch.from_numpy(np.outer(wv, wv).astype(np.float32)).to(device)

    def infer_one(c, tta):
        v = F.pad(torch.from_numpy(c).to(device)[None].float(), (t_sz, t_sz, t_sz, t_sz), mode="reflect")[0][AC.FWD]
        n0 = v.shape[1]
        acc = torch.zeros(n0, n0, device=device)
        ws = torch.zeros_like(acc)
        pos = [(y, x) for y in range(0, n0 - t_sz + 1, 128) for x in range(0, n0 - t_sz + 1, 128)]
        x = torch.stack([v[:, y : y + t_sz, x_ : x_ + t_sz] for y, x_ in pos])
        out = torch.zeros(len(pos), t_sz, t_sz, device=device)
        ops = [(k, f) for k in range(4) for f in (0, 1)] if tta else [(0, 0)]
        for k, f in ops:
            z = torch.rot90(x, k, (2, 3))
            z = z.flip(3) if f else z
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = model(teacher_model.robust_mad(z[:, None]))[:, 0].float().sigmoid()
            pr = pr.flip(2) if f else pr
            out += torch.rot90(pr, -k, (1, 2)) / len(ops)
        for (y, x_), p in zip(pos, out):
            acc[y : y + t_sz, x_ : x_ + t_sz] += p * hw
            ws[y : y + t_sz, x_ : x_ + t_sz] += hw
        return (acc / ws.clamp_min(1e-6))[t_sz : t_sz + 512, t_sz : t_sz + 512].cpu().numpy().astype(np.float16)

    fwd_tta, rev_tta, fwd_1x, rev_1x = [], [], [], []
    for it in eval_841:
        c_fwd = it["ct"]
        c_rev = c_fwd[::-1].copy()
        fwd_tta.append(infer_one(c_fwd, True))
        rev_tta.append(infer_one(c_rev, True))
        fwd_1x.append(infer_one(c_fwd, False))
        rev_1x.append(infer_one(c_rev, False))

    fwd_tta = np.stack(fwd_tta)
    rev_tta = np.stack(rev_tta)
    fwd_1x = np.stack(fwd_1x)
    rev_1x = np.stack(rev_1x)
    np.savez_compressed(cache_fp, fwd_tta=fwd_tta, rev_tta=rev_tta, fwd_1x=fwd_1x, rev_1x=rev_1x)
    del model
    torch.cuda.empty_cache()
    return fwd_tta, rev_tta, fwd_1x, rev_1x


@torch.inference_mode()
def infer_hf_epoch9(ct_16hw, stride=32, batch_size=32, tta=4, seamless=True, device="cuda", model=None):
    """Run Studio hf-epoch-9 223M DeepResidualUNet (clip(raw,0,200)/255, central 96x96)."""
    if model is None:
        spec = importlib.util.spec_from_file_location("hf_epoch9_model", str(HF_EPOCH9_DIR / "model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.DeepResidualUNet(deeper=False)
        model.load_state_dict(load_file(str(HF_EPOCH9_DIR / "model.safetensors"), device="cpu"), strict=True)
        model = model.eval().to(device)

    _, h, w = ct_16hw.shape
    if not seamless:
        # Native stride=96 reflect-padded central-96 inference matching hf-epoch-9/inference.py
        out = np.zeros((h, w), dtype=np.float32)
        coords = [(y, x) for y in range(0, h, 96) for x in range(0, w, 96)]
        for i in range(0, len(coords), batch_size):
            bc = coords[i : i + batch_size]
            crops = []
            for y, x in bc:
                y0, x0 = y - 16, x - 16
                tile = ct_16hw[:, max(0, y0) : min(h, y0 + 128), max(0, x0) : min(w, x0 + 128)]
                padding = ((0, 0), (max(0, -y0), max(0, y0 + 128 - h)), (max(0, -x0), max(0, x0 + 128 - w)))
                if any(a or b for a, b in padding):
                    tile = np.pad(tile, padding, mode="reflect")
                crops.append(tile)
            raw = np.stack(crops)
            t = torch.from_numpy(raw[:, None]).to(device=device, dtype=torch.float32).clamp_(0, 200).div_(255.0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(t)[:, 0, 16:112, 16:112].float().cpu().numpy()
            for (y, x), tile_lg in zip(bc, lg):
                hh, ww = min(96, h - y), min(96, w - x)
                out[y : y + hh, x : x + ww] = tile_lg[:hh, :ww]
        return out, model

    # Seamless Hann-96 logit averaging with 4x TTA
    pad = 32
    ct_pad = np.pad(ct_16hw, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    hp, wp = ct_pad.shape[1], ct_pad.shape[2]
    ys = list(range(0, max(1, hp - 128 + 1), stride))
    if ys[-1] + 128 < hp:
        ys.append(hp - 128)
    xs = list(range(0, max(1, wp - 128 + 1), stride))
    if xs[-1] + 128 < wp:
        xs.append(wp - 128)
    win = np.zeros(128, dtype=np.float32)
    win[16:112] = np.hanning(96).astype(np.float32) + 1e-3
    win2d = torch.from_numpy(np.outer(win, win)).to(device)
    acc = torch.zeros((hp, wp), device=device, dtype=torch.float32)
    wgt = torch.zeros((hp, wp), device=device, dtype=torch.float32)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        bc = coords[i : i + batch_size]
        arr = np.stack([ct_pad[:, y : y + 128, x : x + 128] for y, x in bc])
        t = torch.from_numpy(arr[:, None]).to(device=device, dtype=torch.float32).clamp_(0, 200).div_(255.0)
        lg_acc = torch.zeros((len(bc), 128, 128), device=device, dtype=torch.float32)
        for krot in range(tta):
            xr = t.rot90(krot, (-2, -1)) if krot else t
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(xr)[:, 0].float()
            if krot:
                lg = lg.rot90(-krot, (-2, -1))
            lg_acc += lg / float(tta)
        for (y, x), lg in zip(bc, lg_acc, strict=True):
            acc[y : y + 128, x : x + 128] += lg * win2d
            wgt[y : y + 128, x : x + 128] += win2d
    return (acc / wgt.clamp_min(1e-6))[pad : pad + h, pad : pad + w].cpu().numpy(), model


@torch.inference_mode()
def lscore_res(net, P, res=192, nshuf=4):
    """Arrangement-contrast LetterSeg referee score supporting both 192px (v1/v3) and 256px (v4)."""
    k_top = max(1, round(40 * (res / 192.0) ** 2))

    def pr(Q):
        x = PG.soft_rank(F.adaptive_avg_pool2d(Q[None, None], res)).view(1, 1, res, res)
        ctr = torch.sigmoid(net(x)[2].float())[0, 0]
        return float(ctr.flatten().topk(k_top).values.mean())

    a = pr(P)
    out = []
    for s in range(nshuf):
        g = torch.Generator(device=P.device)
        g.manual_seed(s)
        out.append(a - pr(shuf(P, g)))
    return float(np.mean(out))


@torch.inference_mode()
def referee_score_map(prob_hw, mask_hw, nets, res=192, device="cuda"):
    """Compute mirror-invariant LetterSeg arrangement-contrast across valid 1 cm frames."""
    h, w = prob_hw.shape
    frames = [
        (y, x)
        for y in range(0, h - 1023, 384)
        for x in range(0, w - 1023, 384)
        if mask_hw[y : y + 1024, x : x + 1024].mean() >= 0.30
    ]
    # Replace NaNs (if any on stored maps) with median finite value
    clean = prob_hw.astype(np.float32).copy()
    bad = ~np.isfinite(clean)
    if bad.any():
        clean[bad] = float(np.nanmedian(clean)) if np.isfinite(clean).any() else 0.0
    T = torch.from_numpy(clean).to(device)
    scores = []
    for y, x in frames:
        sub = T[y : y + 1024, x : x + 1024]
        sA = 0.5 * (lscore_res(nets["A"], sub, res=res) + lscore_res(nets["A"], sub.flip(1), res=res))
        sB = 0.5 * (lscore_res(nets["B"], sub, res=res) + lscore_res(nets["B"], sub.flip(1), res=res))
        scores.append(0.5 * (sA + sB))
    return {"ls_mean": float(np.mean(scores)), "ls_max": float(np.max(scores)), "n_frames": len(frames)}


def load_letterseg_suites(device="cuda"):
    suites = {}
    suites["v1"] = (192, {"A": LSM.load("foldA"), "B": LSM.load("foldB")})
    if (ROOT / "outputs/letterseg/foldA_v3_long.pt").exists() and (ROOT / "outputs/letterseg/foldB_v3_long.pt").exists():
        suites["v3_long"] = (192, {"A": LSM.load("foldA_v3_long"), "B": LSM.load("foldB_v3_long")})
    if (ROOT / "outputs/letterseg/foldA_v4.pt").exists() and (ROOT / "outputs/letterseg/foldB_v4.pt").exists():
        nA = LetterSegV4(pretrained_backbone=False).to(device)
        nA.load_state_dict(torch.load(ROOT / "outputs/letterseg/foldA_v4.pt", map_location="cpu", weights_only=True))
        nB = LetterSegV4(pretrained_backbone=False).to(device)
        nB.load_state_dict(torch.load(ROOT / "outputs/letterseg/foldB_v4.pt", map_location="cpu", weights_only=True))
        suites["v4"] = (256, {"A": nA.eval(), "B": nB.eval()})
    if (ROOT / "outputs/letterseg/foldA_v5.pt").exists() and (ROOT / "outputs/letterseg/foldB_v5.pt").exists():
        nA = LetterSegV4(pretrained_backbone=False).to(device)
        nA.load_state_dict(torch.load(ROOT / "outputs/letterseg/foldA_v5.pt", map_location="cpu", weights_only=True))
        nB = LetterSegV4(pretrained_backbone=False).to(device)
        nB.load_state_dict(torch.load(ROOT / "outputs/letterseg/foldB_v5.pt", map_location="cpu", weights_only=True))
        suites["v5"] = (192, {"A": nA.eval(), "B": nB.eval()})
    return suites


def score_surface(prob_fwd, prob_rev, w_item):
    m = w_item["mask"] & np.isfinite(prob_fwd)
    ink = w_item["ink"]
    entry = {
        "cover": float(m.sum() / w_item["mask"].sum()),
        "n_px": int(m.sum()),
        "ap": float(average_precision_score(ink[m], prob_fwd[m])),
        "auc": float(roc_auc_score(ink[m], prob_fwd[m])),
        "seam_ratio": seam_ratio(np.nan_to_num(prob_fwd, nan=0.0)),
        "bare_mean_prob": float(prob_fwd[m & (~ink)].mean()),
        "ink_mean_prob": float(prob_fwd[m & ink].mean()),
    }
    if prob_rev is not None:
        mr = w_item["mask"] & np.isfinite(prob_rev)
        entry["rev_auc"] = float(roc_auc_score(ink[mr], prob_rev[mr]))
        entry["rev_ap"] = float(average_precision_score(ink[mr], prob_rev[mr]))
    else:
        entry["rev_auc"] = None
        entry["rev_ap"] = None
    return entry


def score_0841(probs_fwd, probs_rev, eval_841):
    pf, pr, yt = [], [], []
    for i, it in enumerate(eval_841):
        m = it["mask"] > 0
        pf.append(probs_fwd[i][m].astype(np.float32))
        pr.append(probs_rev[i][m].astype(np.float32))
        yt.append(it["mask"][m] == 2)
    pf, pr, yt = np.concatenate(pf), np.concatenate(pr), np.concatenate(yt)
    return {
        "n_px": int(len(yt)),
        "prev": float(yt.mean()),
        "ap": float(average_precision_score(yt, pf)),
        "auc": float(roc_auc_score(yt, pf)),
        "rev_ap": float(average_precision_score(yt, pr)),
        "rev_auc": float(roc_auc_score(yt, pr)),
    }


def cache_get_or_run(tag, fn):
    fp = CACHE / f"{tag}.npz"
    if fp.exists():
        return dict(np.load(fp))
    data = fn()
    np.savez_compressed(fp, **{k: v.astype(np.float16) for k, v in data.items()})
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    t0 = time.monotonic()

    sha = script_sha256()
    print(f"=== LOCKED EVAL (sha256={sha[:16]}...) ===", flush=True)

    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    eval_1447 = [load_pherc1447_locked("w058"), load_pherc1447_locked("w060")]
    w58, w60 = eval_1447
    for w in eval_1447:
        print(f"  {w['name']}: crop={w['ct'].shape}, mask_px={w['mask'].sum():,}, prev={w['ink'][w['mask']].mean():.3f}", flush=True)

    # 1) argus-v3 exact zero-shot reference
    print("\n--- 1. argus-v3 exact same-pixel reference ---", flush=True)
    a841_fwd_tta, a841_rev_tta, a841_fwd_1x, a841_rev_1x = run_argus_0841(eval_841, device=device)
    maps_1447 = {}  # tag -> {w058_fwd, w058_rev, w060_fwd, w060_rev}
    maps_0841 = {}  # tag -> {fwd, rev}

    maps_0841["argus-v3"] = {"fwd": a841_fwd_tta.astype(np.float32), "rev": a841_rev_tta.astype(np.float32)}
    maps_1447["argus-v3"] = {
        "w058_fwd": load_stored_1447_map(w58, "argus"),
        "w058_rev": load_stored_1447_map(w58, "argus_rev"),
        "w060_fwd": load_stored_1447_map(w60, "argus"),
        "w060_rev": load_stored_1447_map(w60, "argus_rev"),
    }
    for pub in ("argus256tta", "tequila", "ink9um"):
        maps_1447[pub] = {
            "w058_fwd": load_stored_1447_map(w58, pub),
            "w058_rev": None,
            "w060_fwd": load_stored_1447_map(w60, pub),
            "w060_rev": None,
        }

    # 2) Studio hf-epoch-9 (74,250-update 223M DeepResidualUNet) zero-shot on PHerc1447 ONLY!
    print("\n--- 2. Studio hf-epoch-9 (223M, 74,250 updates, 814+841+0009B -> ZERO-SHOT on PHerc1447 ONLY) ---", flush=True)
    hf_cache = CACHE / "hf_epoch9_1447.npz"
    if hf_cache.exists() and not args.no_cache:
        z = np.load(hf_cache)
        hf_data = {k: z[k].astype(np.float32) for k in z.files}
    else:
        hf_model = None
        hf_data = {}
        for w in eval_1447:
            wn = w["w"]
            t_w = time.monotonic()
            lg_nat, hf_model = infer_hf_epoch9(w["ct"], seamless=False, batch_size=32, device=device, model=hf_model)
            lg_nat_r, hf_model = infer_hf_epoch9(w["ct"][::-1].copy(), seamless=False, batch_size=32, device=device, model=hf_model)
            lg_sea, hf_model = infer_hf_epoch9(w["ct"], stride=64, batch_size=32, tta=1, seamless=True, device=device, model=hf_model)
            lg_sea_r, hf_model = infer_hf_epoch9(w["ct"][::-1].copy(), stride=64, batch_size=32, tta=1, seamless=True, device=device, model=hf_model)
            hf_data[f"{wn}_nat_fwd"] = sigmoid_np(lg_nat)
            hf_data[f"{wn}_nat_rev"] = sigmoid_np(lg_nat_r)
            hf_data[f"{wn}_sea_fwd"] = sigmoid_np(lg_sea)
            hf_data[f"{wn}_sea_rev"] = sigmoid_np(lg_sea_r)
            print(f"    hf-epoch-9 {wn} done in {time.monotonic() - t_w:.1f}s", flush=True)
        np.savez_compressed(hf_cache, **{k: v.astype(np.float16) for k, v in hf_data.items()})
        del hf_model
        torch.cuda.empty_cache()

    maps_1447["hf-epoch-9_native"] = {
        "w058_fwd": hf_data["w058_nat_fwd"], "w058_rev": hf_data["w058_nat_rev"],
        "w060_fwd": hf_data["w060_nat_fwd"], "w060_rev": hf_data["w060_nat_rev"],
    }
    maps_1447["hf-epoch-9_seamless"] = {
        "w058_fwd": hf_data["w058_sea_fwd"], "w058_rev": hf_data["w058_sea_rev"],
        "w060_fwd": hf_data["w060_sea_fwd"], "w060_rev": hf_data["w060_sea_rev"],
    }

    # 3) Our key ResUNet checkpoints (128px & 384px)
    print("\n--- 3. Our ResUNet Checkpoints (fwd + rev on 0841, w058, w060) ---", flush=True)
    ours_specs = [
        ("pretrained_base_100pct", "128", lambda: ResUNetHybridSeg((24, 48, 96, 192), 320, True), GATE_DIR / "pretrained_base_100pct_best.pt"),
        ("scratch_scaled_100pct", "128", lambda: ResUNetHybridSeg((32, 64, 128, 256), 384, True), GATE_DIR / "scratch_scaled_100pct_best.pt"),
        ("resunet384_scratch", "384", lambda: ResUNet384Seg(bot_w=320, attn_layers=3), OUT384 / "resunet384_scratch_best.pt"),
        ("resunet384_pretrained", "384", lambda: ResUNet384Seg(bot_w=320, attn_layers=3), OUT384 / "resunet384_pretrained_best.pt"),
    ]

    for name, kind, ctor, ckpt in ours_specs:
        cfp = CACHE / f"{name}.npz"
        if cfp.exists() and not args.no_cache:
            z = np.load(cfp)
            d = {k: z[k].astype(np.float32) for k in z.files}
        else:
            model = ctor().to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model.eval()
            p841_f, p841_r = [], []
            for it in eval_841:
                if kind == "128":
                    lg_f = infer_seamless(model, it["ct"], it["q10"], it["iqr"], stride=32, norm_mode="global", tta=4)
                    lg_r = infer_seamless(model, it["ct"][::-1].copy(), it["q10"], it["iqr"], stride=32, norm_mode="global", tta=4)
                else:
                    lg_f = infer_seamless_384(model, it["ct"], stride=96, batch_size=8, tta=4)
                    lg_r = infer_seamless_384(model, it["ct"][::-1].copy(), stride=96, batch_size=8, tta=4)
                p841_f.append(sigmoid_np(lg_f))
                p841_r.append(sigmoid_np(lg_r))
            d = {"p841_fwd": np.stack(p841_f), "p841_rev": np.stack(p841_r)}
            for w in eval_1447:
                wn = w["w"]
                if kind == "128":
                    lg_f = infer_seamless(model, w["ct"], w["q10"], w["iqr"], stride=32, norm_mode="global", tta=4)
                    lg_r = infer_seamless(model, w["ct"][::-1].copy(), w["q10"], w["iqr"], stride=32, norm_mode="global", tta=4)
                else:
                    lg_f = infer_seamless_384(model, w["ct"], stride=96, batch_size=8, tta=4)
                    lg_r = infer_seamless_384(model, w["ct"][::-1].copy(), stride=96, batch_size=8, tta=4)
                d[f"{wn}_fwd"] = sigmoid_np(lg_f)
                d[f"{wn}_rev"] = sigmoid_np(lg_r)
            np.savez_compressed(cfp, **{k: v.astype(np.float16) for k, v in d.items()})
            del model
            torch.cuda.empty_cache()

        maps_0841[name] = {"fwd": d["p841_fwd"], "rev": d["p841_rev"]}
        maps_1447[name] = {
            "w058_fwd": d["w058_fwd"], "w058_rev": d["w058_rev"],
            "w060_fwd": d["w060_fwd"], "w060_rev": d["w060_rev"],
        }

    # 4) Score all models + LetterSeg refereeing suites
    print("\n--- 4. Scoring All Models & Hypothesis (2) LetterSeg Refereeing ---", flush=True)
    ls_suites = load_letterseg_suites(device=device)
    print(f"  Loaded LetterSeg suites: {list(ls_suites.keys())}", flush=True)

    results = {
        "script_sha256": sha,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "models": {},
        "ensembles_vs_argus": {},
        "referee_summary": {},
    }

    order = [
        "argus-v3",
        "argus256tta",
        "tequila",
        "ink9um",
        "hf-epoch-9_native",
        "hf-epoch-9_seamless",
        "pretrained_base_100pct",
        "scratch_scaled_100pct",
        "resunet384_scratch",
        "resunet384_pretrained",
    ]

    for name in order:
        row = {}
        if name in maps_0841:
            row["PHerc0841"] = score_0841(maps_0841[name]["fwd"], maps_0841[name]["rev"], eval_841)
            if name == "argus-v3":
                row["PHerc0841_1x"] = score_0841(a841_fwd_1x.astype(np.float32), a841_rev_1x.astype(np.float32), eval_841)
        elif name.startswith("hf-epoch-9"):
            row["PHerc0841"] = {"excluded": "trained_on_PHerc0841"}

        m1447 = maps_1447[name]
        for w in eval_1447:
            wn = w["w"]
            ent = score_surface(m1447[f"{wn}_fwd"], m1447[f"{wn}_rev"], w)
            ent["referee"] = {}
            for sname, (res, nets) in ls_suites.items():
                rf_f = referee_score_map(m1447[f"{wn}_fwd"], w["mask"], nets, res=res, device=device)
                rf_r = referee_score_map(m1447[f"{wn}_rev"], w["mask"], nets, res=res, device=device) if m1447[f"{wn}_rev"] is not None else None
                ent["referee"][sname] = {
                    "ls_fwd": rf_f["ls_mean"],
                    "ls_fwd_max": rf_f["ls_max"],
                    "ls_rev": rf_r["ls_mean"] if rf_r else None,
                    "ls_gap": (rf_f["ls_mean"] - rf_r["ls_mean"]) if rf_r else None,
                }
            row[w["name"]] = ent

        aps_1447 = [row["PHerc1447_w058"]["ap"], row["PHerc1447_w060"]["ap"]]
        aucs_1447 = [row["PHerc1447_w058"]["auc"], row["PHerc1447_w060"]["auc"]]
        row["macro_1447_ap"] = float(np.mean(aps_1447))
        row["macro_1447_auc"] = float(np.mean(aucs_1447))
        if "PHerc0841" in row and "ap" in row["PHerc0841"]:
            row["macro_3surf_ap"] = float(np.mean([row["PHerc0841"]["ap"]] + aps_1447))
            row["macro_3surf_auc"] = float(np.mean([row["PHerc0841"]["auc"]] + aucs_1447))

        results["models"][name] = row
        s841 = f"{row['PHerc0841']['ap']:.3f}/{row['PHerc0841']['auc']:.3f} (rev {row['PHerc0841']['rev_auc']:.2f})" if ("PHerc0841" in row and "ap" in row["PHerc0841"]) else "EXCLUDED/N/A       "
        r58, r60 = row["PHerc1447_w058"], row["PHerc1447_w060"]
        rev58 = f"{r58['rev_auc']:.2f}" if r58["rev_auc"] is not None else " -- "
        rev60 = f"{r60['rev_auc']:.2f}" if r60["rev_auc"] is not None else " -- "
        m3 = f"{row['macro_3surf_ap']:.3f}/{row['macro_3surf_auc']:.3f}" if "macro_3surf_ap" in row else "   --    "
        print(
            f"  [{name:23s}] 841={s841} | w058={r58['ap']:.3f}/{r58['auc']:.3f}(r={rev58}) | "
            f"w060={r60['ap']:.3f}/{r60['auc']:.3f}(r={rev60}) | 1447={row['macro_1447_ap']:.3f}/{row['macro_1447_auc']:.3f} | 3S={m3}",
            flush=True,
        )

    # 5) Gate G4: Ensemble complementarity with argus-v3
    print("\n--- 5. Gate G4 Ensemble Check (argus-v3 + ResUNet) ---", flush=True)
    arg_r = results["models"]["argus-v3"]
    for name in ("pretrained_base_100pct", "scratch_scaled_100pct", "resunet384_scratch", "resunet384_pretrained", "hf-epoch-9_seamless"):
        ens_row = {}
        for mode in ("prob_50_50", "logit_50_50", "prob_70_30"):
            w_arg = 0.7 if mode == "prob_70_30" else 0.5
            w_m = 1.0 - w_arg
            sub_res = {}
            for w in eval_1447:
                wn = w["w"]
                pa = maps_1447["argus-v3"][f"{wn}_fwd"]
                pm = maps_1447[name][f"{wn}_fwd"]
                comb = sigmoid_np(w_arg * logit_np(pa) + w_m * logit_np(pm)) if mode.startswith("logit") else (w_arg * pa + w_m * pm)
                m = w["mask"] & np.isfinite(comb)
                ap = float(average_precision_score(w["ink"][m], comb[m]))
                auc = float(roc_auc_score(w["ink"][m], comb[m]))
                sub_res[w["name"]] = {"ap": ap, "auc": auc, "delta_ap_vs_argus": ap - arg_r[w["name"]]["ap"]}
            if name in maps_0841:
                pa8 = maps_0841["argus-v3"]["fwd"]
                pm8 = maps_0841[name]["fwd"]
                c8 = sigmoid_np(w_arg * logit_np(pa8) + w_m * logit_np(pm8)) if mode.startswith("logit") else (w_arg * pa8 + w_m * pm8)
                pf, yt = [], []
                for i, it in enumerate(eval_841):
                    mm = it["mask"] > 0
                    pf.append(c8[i][mm])
                    yt.append(it["mask"][mm] == 2)
                pf, yt = np.concatenate(pf), np.concatenate(yt)
                ap8 = float(average_precision_score(yt, pf))
                auc8 = float(roc_auc_score(yt, pf))
                sub_res["PHerc0841"] = {"ap": ap8, "auc": auc8, "delta_ap_vs_argus": ap8 - arg_r["PHerc0841"]["ap"]}
                sub_res["delta_3surf_ap"] = float(np.mean([sub_res["PHerc0841"]["delta_ap_vs_argus"], sub_res["PHerc1447_w058"]["delta_ap_vs_argus"], sub_res["PHerc1447_w060"]["delta_ap_vs_argus"]]))
            sub_res["delta_1447_ap"] = float(np.mean([sub_res["PHerc1447_w058"]["delta_ap_vs_argus"], sub_res["PHerc1447_w060"]["delta_ap_vs_argus"]]))
            ens_row[mode] = sub_res
        results["ensembles_vs_argus"][name] = ens_row
        p50 = ens_row["prob_50_50"]
        l50 = ens_row["logit_50_50"]
        p70 = ens_row["prob_70_30"]
        d3 = f"Δ3S={p70['delta_3surf_ap']:+.4f}" if "delta_3surf_ap" in p70 else "Δ3S=N/A   "
        print(
            f"  [argus + {name:22s}] prob50 Δ1447={p50['delta_1447_ap']:+.4f} | logit50 Δ1447={l50['delta_1447_ap']:+.4f} | "
            f"prob70/30 Δ1447={p70['delta_1447_ap']:+.4f} ({d3})",
            flush=True,
        )

    # 6) Hypothesis (2) Refereeing Summary: Spearman rho vs true AP/AUC & mean fwd-rev separation
    print("\n--- 6. Hypothesis (2) Refereeing Benchmark on PHerc1447 (v1 vs v3_long vs v4) ---", flush=True)
    for sname in ls_suites:
        ref_s = {}
        for wn in ("PHerc1447_w058", "PHerc1447_w060"):
            aps, aucs, ls_f, ls_g, names_all, names_gap = [], [], [], [], [], []
            for mname in order:
                ent = results["models"][mname][wn]
                rf = ent["referee"][sname]
                aps.append(ent["ap"]); aucs.append(ent["auc"]); ls_f.append(rf["ls_fwd"]); names_all.append(mname)
                if rf["ls_gap"] is not None:
                    ls_g.append((ent["ap"], ent["auc"], rf["ls_fwd"], rf["ls_rev"], rf["ls_gap"], mname))
            rho_ap = float(spearmanr(aps, ls_f).statistic)
            rho_auc = float(spearmanr(aucs, ls_f).statistic)
            rho_gap_ap = float(spearmanr([x[0] for x in ls_g], [x[4] for x in ls_g]).statistic) if len(ls_g) >= 3 else None
            mean_gap = float(np.mean([x[4] for x in ls_g])) if ls_g else None
            pos_gap_frac = float(np.mean([x[4] > 0 for x in ls_g])) if ls_g else None
            ref_s[wn] = {
                "spearman_ls_fwd_vs_ap": rho_ap,
                "spearman_ls_fwd_vs_auc": rho_auc,
                "spearman_ls_gap_vs_ap": rho_gap_ap,
                "mean_fwd_minus_rev": mean_gap,
                "frac_fwd_gt_rev": pos_gap_frac,
                "per_model": {m: results["models"][m][wn]["referee"][sname] for m in order},
            }
            print(
                f"  [{sname:7s}] {wn}: rho(ls_fwd, AP)={rho_ap:+.3f}, rho(ls_fwd, AUC)={rho_auc:+.3f}, "
                f"rho(gap, AP)={rho_gap_ap:+.3f}, mean(fwd-rev)={mean_gap:+.4f}, fwd>rev={pos_gap_frac:.0%}",
                flush=True,
            )
        results["referee_summary"][sname] = ref_s

    write_json(OUT / "results.json", results)
    print(f"\nSaved locked_eval results to {OUT / 'results.json'} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
