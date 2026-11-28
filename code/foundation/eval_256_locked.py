"""Fast GPU-resident 256x256 central-192 Hann locked zero-shot evaluator on GB10 / L40S.

Evaluates 256x256 ResUNetHybridLooped (or Deep/Base) checkpoints — or a uniform Model Soup of
multiple checkpoints (`--ckpt a.pt b.pt ...`) — on the exact locked zero-shot pixels:
  - PHerc0841 (48 Studio mixed tiles, seed=99, fwd + rev-depth null)
  - PHerc1447 w058 & w060 (exact locked crops, fwd + rev-depth null, 512px block-bootstrap 95% CIs,
    paired CIs vs argus256tta and vs our 128px 6-ckpt 3-Arch TransSSL baseline).

Uses GPU-resident uint8 CT slicing, Triton `exact_384` MAD, `BF16GroupNorm`, `torch.compile`,
central-192 Hann stitching (`win[32:224, 32:224]`, stride=64 = 3x overlap), and exact `--mask-only`
patch skip (zero difference on scored pixels).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("code/foundation", "code/unread", "code/letters_truth", "code/scoring_eval/hw"):
    _ps = str(ROOT / _p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from fast_ct_ops import configure_cuda_fast_defaults, enable_bf16_groupnorm, prepare_mad_dz_16_triton, prepare_mad_dz_16_fast
from resunet_hybrid_arch import enable_yarn_2d
from resunet_variants import ResUNetHybridDeep, ResUNetHybridLooped


def _best_amp_dtype(device: str = "cuda") -> torch.dtype:
    if device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _hann_central_window(crop_size: int = 256, margin: int = 32, device: str = "cuda") -> torch.Tensor:
    inner = crop_size - 2 * margin
    w1 = torch.hann_window(inner, periodic=False, device=device, dtype=torch.float32).clamp_min(1e-3)
    w2 = w1[:, None] * w1[None, :]
    return w2  # (inner, inner)


def _compute_grid_256(h: int, w: int, crop_size: int = 256, margin: int = 32, stride: int = 64, mask_hw: np.ndarray | None = None):
    inner = crop_size - 2 * margin
    hp, wp = h + 2 * margin, w + 2 * margin
    ys = list(range(0, max(1, hp - crop_size + 1), stride))
    if ys[-1] + crop_size < hp:
        ys.append(hp - crop_size)
    xs = list(range(0, max(1, wp - crop_size + 1), stride))
    if xs[-1] + crop_size < wp:
        xs.append(wp - crop_size)
    coords = []
    for y in ys:
        y_img0, y_img1 = y, min(h, y + inner)
        for x in xs:
            if mask_hw is not None:
                x_img0, x_img1 = x, min(w, x + inner)
                if not mask_hw[y_img0:y_img1, x_img0:x_img1].any():
                    continue
            coords.append((y, x))
    return hp, wp, coords


def _d4_apply(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply D4 dihedral transform k in 0..7 on (B, C, D, H, W)."""
    rot = k % 4
    flip = k >= 4
    if flip:
        x = torch.flip(x, dims=(-1,))
    if rot:
        x = torch.rot90(x, k=rot, dims=(-2, -1))
    return x


def _d4_inv_2d(y: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse D4 transform k in 0..7 on (B, H, W)."""
    rot = k % 4
    flip = k >= 4
    if rot:
        y = torch.rot90(y, k=-rot, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y


@torch.inference_mode()
def infer_seamless_256(
    model_run,
    ct_16hw: np.ndarray,
    *,
    crop_size: int = 256,
    margin: int = 32,
    stride: int = 64,
    tta: int = 4,
    batch_size: int = 32,
    mask_hw: np.ndarray | None = None,
    z_flip: bool = False,
    use_triton: bool = True,
    device: str = "cuda",
) -> tuple[np.ndarray, int]:
    """GPU-resident 256x256 central-192 Hann sliding-window inference returning (H, W) probabilities."""
    inner = crop_size - 2 * margin
    _, h, w = ct_16hw.shape
    hp, wp, coords = _compute_grid_256(h, w, crop_size=crop_size, margin=margin, stride=stride, mask_hw=mask_hw)
    if not coords:
        return np.zeros((h, w), dtype=np.float32), 0

    ct_src = ct_16hw[::-1] if z_flip else ct_16hw
    # Reflect-pad spatial borders in uint8 on CPU (avoids float32 peak RAM and CUDA 32-bit index limit on >2.1B element wraps!)
    ct_pad_np = np.pad(ct_src, ((0, 0), (margin, margin), (margin, margin)), mode="reflect")
    ct_on_gpu = ct_pad_np.size <= 1_500_000_000
    ct_pad = torch.from_numpy(np.ascontiguousarray(ct_pad_np)).to(device) if ct_on_gpu else None

    win = _hann_central_window(crop_size, margin, device=device)  # (inner, inner)
    acc = torch.zeros((h + inner, w + inner), device=device, dtype=torch.float32)
    wsum = torch.zeros((h + inner, w + inner), device=device, dtype=torch.float32)

    n_total = len(coords)
    n_fwd = 0
    # Batch size in patch units (each patch runs `tta` orientations inside one static batch if possible)
    patch_bs = max(1, batch_size // tta)

    for s0 in range(0, n_total, patch_bs):
        batch_coords = coords[s0 : s0 + patch_bs]
        nb = len(batch_coords)
        if ct_on_gpu:
            patches = torch.empty((nb, 16, crop_size, crop_size), device=device, dtype=torch.uint8)
            for j, (yy, xx) in enumerate(batch_coords):
                patches[j] = ct_pad[:, yy : yy + crop_size, xx : xx + crop_size]
        else:
            patches_np = np.empty((nb, 16, crop_size, crop_size), dtype=np.uint8)
            for j, (yy, xx) in enumerate(batch_coords):
                patches_np[j] = ct_pad_np[:, yy : yy + crop_size, xx : xx + crop_size]
            patches = torch.from_numpy(patches_np).to(device, non_blocking=True)

        x_norm = prepare_mad_dz_16_triton(patches) if use_triton else prepare_mad_dz_16_fast(patches, mode="exact_384")
        if tta == 1:
            x_in = x_norm
        else:
            x_in = torch.cat([_d4_apply(x_norm, k) for k in range(tta)], dim=0)

        # Static pad to fixed batch_size for zero torch.compile recompilation!
        cur_b = x_in.shape[0]
        if cur_b < batch_size:
            pad_n = batch_size - cur_b
            x_in = torch.cat([x_in, x_in[:1].expand(pad_n, -1, -1, -1, -1)], dim=0)

        with torch.amp.autocast("cuda", dtype=_best_amp_dtype(device)):
            lg_all = model_run(x_in)[:cur_b].float()
        n_fwd += cur_b

        if tta == 1:
            lg = lg_all[:, margin : margin + inner, margin : margin + inner]
        else:
            lg_views = lg_all.view(tta, nb, crop_size, crop_size)
            lg_sum = torch.zeros((nb, inner, inner), device=device, dtype=torch.float32)
            for k in range(tta):
                inv = _d4_inv_2d(lg_views[k], k)
                lg_sum += inv[:, margin : margin + inner, margin : margin + inner]
            lg = lg_sum / float(tta)

        # Scatter-add weighted central-192 logits
        w_lg = lg * win.unsqueeze(0)
        for j, (yy, xx) in enumerate(batch_coords):
            acc[yy : yy + inner, xx : xx + inner] += w_lg[j]
            wsum[yy : yy + inner, xx : xx + inner] += win

    valid = wsum[:h, :w] > 0
    logits_out = torch.zeros((h, w), device=device, dtype=torch.float32)
    logits_out[valid] = acc[:h, :w][valid] / wsum[:h, :w][valid]
    probs_out = torch.sigmoid(logits_out.clamp(-15.0, 15.0))
    probs_out[~valid] = float("nan")
    return probs_out.cpu().numpy(), n_fwd


def load_model_or_soup(ckpt_paths: list[str], device: str = "cuda", yarn_base_grid: int | None = None):
    """Load one checkpoint or compute a uniform Model Soup across multiple checkpoints."""
    sds = []
    meta_ref = None
    for p in ckpt_paths:
        raw = torch.load(p, map_location="cpu", weights_only=True)
        sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        sds.append(sd)
        if meta_ref is None and isinstance(raw, dict):
            meta_ref = raw
    if len(sds) == 1:
        merged = sds[0]
    else:
        merged = {}
        for k in sds[0]:
            if sds[0][k].is_floating_point():
                merged[k] = sum(sd[k].float() for sd in sds).div(len(sds)).to(sds[0][k].dtype)
            else:
                merged[k] = sds[0][k]
    arch_cls = (meta_ref or {}).get("arch_cls", "ResUNetHybridLooped")
    arch_kw = (meta_ref or {}).get("arch_kwargs") or {"ch": (24, 48, 96, 192), "bot_w": 320, "n_loops": 6, "cell_layers": 1, "fast_stem": True}
    if arch_cls == "ResUNetHybridDeep":
        model = ResUNetHybridDeep(**arch_kw).to(device).eval()
    else:
        model = ResUNetHybridLooped(**arch_kw).to(device).eval()
    model.load_state_dict(merged, strict=True)
    ybg = yarn_base_grid if yarn_base_grid is not None else (meta_ref or {}).get("yarn_base_grid")
    if ybg is not None and int(ybg) > 0:
        n_y = enable_yarn_2d(model, base_grid=int(ybg))
        print(f"  Enabled 2D-YaRN (base_grid={int(ybg)}) on {n_y} RoPE2D modules", flush=True)
    if _best_amp_dtype(device) == torch.bfloat16:
        enable_bf16_groupnorm(model)
    return model, arch_kw


def main():
    from sklearn.metrics import average_precision_score, roc_auc_score
    from bootstrap_ci import bootstrap_ap_ci_2d, paired_bootstrap_delta_2d, paired_bootstrap_delta_841
    from locked_eval import load_pherc1447_locked, load_stored_1447_map
    from wide_dense_adapt import load_supervised_studio_tiles
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="One or more checkpoints (uniform Model Soup if >1)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs/foundation/sft_256_multiscroll"))
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--margin", type=int, default=32)
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--rev-stride", type=int, default=64)
    ap.add_argument("--tta", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--yarn-base-grid", type=int, default=None, help="Enable 2D-YaRN with this base bottleneck grid (e.g. 32 for 256->384)")
    ap.add_argument("--mask-only", action="store_true", default=True)
    ap.add_argument("--full-canvas", dest="mask_only", action="store_false")
    ap.add_argument("--compile", dest="compile_model", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile_model", action="store_false")
    ap.add_argument("--use-triton", dest="use_triton", action="store_true", default=True)
    ap.add_argument("--no-triton", dest="use_triton", action="store_false")
    args = ap.parse_args()

    configure_cuda_fast_defaults()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    t0 = time.monotonic()
    model, arch_kw = load_model_or_soup(args.ckpts, device=device, yarn_base_grid=args.yarn_base_grid)
    model_run = torch.compile(model, mode="default") if args.compile_model else model
    print(
        f"=== {args.crop_size}px Locked Eval [{args.tag}] | n_ckpts={len(args.ckpts)} | crop={args.crop_size} margin={args.margin} "
        f"stride={args.stride} tta={args.tta} bs={args.batch_size} yarn={args.yarn_base_grid} mask_only={args.mask_only} "
        f"compile={args.compile_model} triton={args.use_triton} ===",
        flush=True,
    )

    eval_841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
    w058 = load_pherc1447_locked("w058")
    w060 = load_pherc1447_locked("w060")

    # 1) PHerc0841 (48 tiles)
    t1 = time.monotonic()
    p841_f = np.empty((len(eval_841), 512, 512), dtype=np.float32)
    p841_r = np.empty((len(eval_841), 512, 512), dtype=np.float32)
    c841 = 0
    for i, it in enumerate(eval_841):
        m = (it["mask"] > 0) if args.mask_only else None
        p841_f[i], nf = infer_seamless_256(model_run, it["ct"], crop_size=args.crop_size, margin=args.margin, stride=args.stride, tta=args.tta, batch_size=args.batch_size, mask_hw=m, z_flip=False, use_triton=args.use_triton, device=device)
        p841_r[i], nr = infer_seamless_256(model_run, it["ct"], crop_size=args.crop_size, margin=args.margin, stride=args.rev_stride, tta=1, batch_size=args.batch_size, mask_hw=m, z_flip=True, use_triton=args.use_triton, device=device)
        c841 += nf + nr
    ys841, ps841, rs841 = [], [], []
    for i, it in enumerate(eval_841):
        m = (it["mask"] > 0) & np.isfinite(p841_f[i])
        ys841.append((it["mask"][m] == 2).astype(np.uint8))
        ps841.append(p841_f[i][m])
        mr = (it["mask"] > 0) & np.isfinite(p841_r[i])
        rs841.append((it["mask"][mr] == 2, p841_r[i][mr]))
    y841 = np.concatenate(ys841); s841 = np.concatenate(ps841)
    ap841 = float(average_precision_score(y841, s841))
    auc841 = float(roc_auc_score(y841, s841))
    rauc841 = float(roc_auc_score(np.concatenate([x[0] for x in rs841]), np.concatenate([x[1] for x in rs841])))
    print(f"  [eval {args.tag}] PHerc0841 done in {time.monotonic()-t1:.1f}s ({c841:,} crops) -> {ap841:.4f}/{auc841:.4f} (rev={rauc841:.2f})", flush=True)

    # 2) PHerc1447 w058 & w060
    res1447 = {}
    maps1447 = {}
    tot_crops = c841
    for wn, wd in (("w058", w058), ("w060", w060)):
        tw = time.monotonic()
        m_hw = wd["mask"] if args.mask_only else None
        pf, nf = infer_seamless_256(model_run, wd["ct"], crop_size=args.crop_size, margin=args.margin, stride=args.stride, tta=args.tta, batch_size=args.batch_size, mask_hw=m_hw, z_flip=False, use_triton=args.use_triton, device=device)
        pr, nr = infer_seamless_256(model_run, wd["ct"], crop_size=args.crop_size, margin=args.margin, stride=args.rev_stride, tta=1, batch_size=args.batch_size, mask_hw=m_hw, z_flip=True, use_triton=args.use_triton, device=device)
        tot_crops += nf + nr
        m = wd["mask"] & np.isfinite(pf)
        ap = float(average_precision_score(wd["ink"][m], pf[m]))
        auc = float(roc_auc_score(wd["ink"][m], pf[m]))
        mr = wd["mask"] & np.isfinite(pr)
        rauc = float(roc_auc_score(wd["ink"][mr], pr[mr]))
        bare_p = float(pf[m & (~wd["ink"])].mean())
        ci = bootstrap_ap_ci_2d(pf, wd["ink"], wd["mask"])["ci95"]
        arg = load_stored_1447_map(wd, "argus256tta")
        vs_arg = paired_bootstrap_delta_2d(pf, arg, wd["ink"], wd["mask"])
        ens_arg = paired_bootstrap_delta_2d(0.5 * arg + 0.5 * pf, arg, wd["ink"], wd["mask"])
        res1447[f"PHerc1447_{wn}"] = {
            "ap": ap, "auc": auc, "rev_auc": rauc, "bare_mean_prob": bare_p, "ci95": ci,
            "paired_vs_argus256tta": vs_arg, "ens50_50_vs_argus256tta": ens_arg,
        }
        maps1447[wn] = (pf, pr)
        print(
            f"  [eval {args.tag}] PHerc1447_{wn} done in {time.monotonic()-tw:.1f}s ({nf+nr:,} crops) -> "
            f"{ap:.4f}/{auc:.4f} (rev={rauc:.2f}, bare={bare_p:.2f} | vs argus={vs_arg['delta']:+.4f} | 50/50+argus={ens_arg['delta']:+.4f})",
            flush=True,
        )

    macro_ap = (ap841 + res1447["PHerc1447_w058"]["ap"] + res1447["PHerc1447_w060"]["ap"]) / 3.0
    macro_auc = (auc841 + res1447["PHerc1447_w058"]["auc"] + res1447["PHerc1447_w060"]["auc"]) / 3.0
    elapsed = time.monotonic() - t0

    res = {
        "tag": args.tag,
        "ckpts": args.ckpts,
        "stride": args.stride,
        "tta": args.tta,
        "PHerc0841": {"ap": ap841, "auc": auc841, "rev_auc": rauc841},
        **res1447,
        "macro_ap": macro_ap,
        "macro_auc": macro_auc,
        "elapsed_s": round(elapsed, 1),
        "total_crops": tot_crops,
    }
    np.savez_compressed(
        out_dir / f"maps_{args.tag}.npz",
        p841_f=p841_f.astype(np.float16), p841_r=p841_r.astype(np.float16),
        w058_f=maps1447["w058"][0].astype(np.float16), w058_r=maps1447["w058"][1].astype(np.float16),
        w060_f=maps1447["w060"][0].astype(np.float16), w060_r=maps1447["w060"][1].astype(np.float16),
    )
    (out_dir / f"eval_{args.tag}.json").write_text(json.dumps(res, indent=2))
    print(
        f"  FINAL [{args.tag:28s}] 841={ap841:.4f}/{auc841:.4f} | "
        f"w058={res1447['PHerc1447_w058']['ap']:.4f}/{res1447['PHerc1447_w058']['auc']:.4f} | "
        f"w060={res1447['PHerc1447_w060']['ap']:.4f}/{res1447['PHerc1447_w060']['auc']:.4f} | "
        f"Macro={macro_ap:.4f}/{macro_auc:.4f} | {elapsed:.1f}s ({tot_crops/elapsed:.1f} crops/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
