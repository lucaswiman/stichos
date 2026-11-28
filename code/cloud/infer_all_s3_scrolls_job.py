"""AWS Batch Spot Array Job worker for end-to-end decoding of all S3 Vesuvius scrolls.

Runs our full production pipeline on each assigned segment from `code/cloud/s3_16scroll_manifest.json`:
  1. Downloads PROD_ALL_SCROLLS (`wide_full3d` + `base_fast`), `argus-v3`, and `LetterSeg` (`foldA`, `foldB`)
     once from S3 onto local ephemeral disk, and compiles each model once for the entire shard.
  2. Idempotent Spot-safe resume: skips any segment whose `summary.json` is already in S3.
  3. Streams each public S3 OME-Zarr surface volume directly from `vesuvius-challenge-open-data` ($0 egress)
     and resamples to exact 9.6 um isotropic.
  4. Runs LetterSeg (`foldA` + `foldB`) arrangement-contrast depth ranging & Z-normal polarity selection.
  5. Generates seamless `ours`, `argus-v3`, and `50/50 ensemble` ink probability maps, scores all three
     with LetterSeg, renders `comparison_panel.jpg`, and uploads compact outputs to S3.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import boto3
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    "code/foundation",
    "code/cloud",
    "code/unread",
    "code/letters_truth",
    "code/scoring_eval",
    "code/scoring_eval/hw",
    "code/scoring_eval/hw/idea4",
    "code/scorer_loss",
    "code/llm_labels",
):
    _ps = str(ROOT / _p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from eval_256_locked import infer_seamless_256, load_model_or_soup
from fast_ct_ops import configure_cuda_fast_defaults
from infer_unread_scroll import (
    _resample_zarr_volume_to_96um,
    _save_preview_jpg,
    depth_range_and_polarity_scan,
    infer_argus_v3,
    load_argus_v3,
    load_letterseg_detectors,
    render_comparison_panel,
    score_full_map_letterseg,
)

MODEL_FILES = {
    "wide": [
        "prod384_wide_full3d_st55_s0_ema.pt",
        "prod384_wide_full3d_st75_s1_ema.pt",
    ],
    "base": [
        "prod384_base_fast_st55_s0_ema.pt",
        "prod384_base_fast_st65_bag_s2_ema.pt",
        "prod384_base_fast_st75_s1_ema.pt",
    ],
    "argus": ["argus-v3.pth"],
    "letterseg": ["foldA.pt", "foldB.pt"],
}


def download_models(s3, bucket: str, model_prefix: str, local_dir: Path) -> dict[str, list[str]]:
    local_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, list[str]] = {}
    for group, fnames in MODEL_FILES.items():
        paths[group] = []
        for fn in fnames:
            dst = local_dir / fn
            if not dst.exists():
                key = f"{model_prefix.rstrip('/')}/{fn}"
                t0 = time.monotonic()
                s3.download_file(bucket, key, str(dst))
                print(f"  [MODEL DL] s3://{bucket}/{key} ({dst.stat().st_size/1e6:.1f} MB in {time.monotonic()-t0:.1f}s)", flush=True)
            paths[group].append(str(dst))
    return paths


def s3_exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except Exception:
        return False


def upload_file_tiered(s3, local_fp: Path, bucket: str, key: str, ia_if_large: bool = False) -> None:
    extra = {}
    if ia_if_large and local_fp.stat().st_size >= 131072:
        extra["StorageClass"] = "STANDARD_IA"
    s3.upload_file(str(local_fp), bucket, key, ExtraArgs=extra or None)


def build_segment_list(manifest_path: Path, scrolls_filter: list[str] | None = None, only_scroll_gid: str = "") -> list[dict]:
    man = json.loads(manifest_path.read_text())
    items = []
    for sid in sorted(man.keys()):
        if scrolls_filter and sid not in scrolls_filter:
            continue
        for seg in man[sid]:
            sg = f"{sid}/{seg['gid']}"
            if only_scroll_gid and sg != only_scroll_gid:
                continue
            items.append({"scroll": sid, **seg})
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--region", default="us-east-2")
    ap.add_argument("--model-prefix", default="models/prod_infer")
    ap.add_argument("--out-prefix", default="models/s3_full_decode_v1")
    ap.add_argument("--manifest", default=str(ROOT / "code/cloud/s3_16scroll_manifest.json"))
    ap.add_argument("--scrolls", nargs="*", default=None, help="Optional subset of scroll IDs")
    ap.add_argument("--only-scroll-gid", default="", help="Run a single SCROLL/GID (smoke test)")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=-1, help="-1 = read AWS_BATCH_JOB_ARRAY_INDEX (else 0)")
    ap.add_argument("--shard-offset", type=int, default=0, help="Added to AWS_BATCH_JOB_ARRAY_INDEX for split-queue sharding")
    ap.add_argument("--max-canvas-px", type=int, default=6144, help="Cap max 9.6 um dimension per segment (0=full)")
    ap.add_argument("--tta", type=int, default=4, choices=[1, 2, 4, 8])
    ap.add_argument("--stride-ours", type=int, default=144)
    ap.add_argument("--stride-argus", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--depth-step", type=int, default=4)
    ap.add_argument("--max-probes", type=int, default=6)
    ap.add_argument("--save-npz", action="store_true", default=True)
    ap.add_argument("--no-save-npz", dest="save_npz", action="store_false")
    ap.add_argument("--force", action="store_true", help="Re-run even if summary.json exists in S3")
    ap.add_argument("--work-dir", default="/tmp/s3_decode_work")
    args = ap.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    configure_cuda_fast_defaults()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    shard_idx = args.shard_idx if args.shard_idx >= 0 else (int(os.environ.get("AWS_BATCH_JOB_ARRAY_INDEX", "0")) + args.shard_offset)
    num_shards = max(1, args.num_shards)

    all_segs = build_segment_list(Path(args.manifest), scrolls_filter=args.scrolls, only_scroll_gid=args.only_scroll_gid)
    # Deterministic interleaved sharding so every worker gets a balanced mix of scrolls & sizes
    my_segs = [seg for i, seg in enumerate(all_segs) if (i % num_shards) == shard_idx]
    print(
        f"=== AWS S3 Decode Worker | shard={shard_idx}/{num_shards} | assigned={len(my_segs)}/{len(all_segs)} segs | "
        f"max_canvas={args.max_canvas_px} | tta={args.tta} | gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} ===",
        flush=True,
    )
    if not my_segs:
        print("No segments assigned to this shard. Exiting cleanly.", flush=True)
        return

    s3 = boto3.client("s3", region_name=args.region)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mpaths = download_models(s3, args.bucket, args.model_prefix, work_dir / "models")

    # Load all models once for the entire shard!
    # Auto-adapt compile/batch for SM75 (T4 16GB) vs SM80+ (L4/A10G/L40S 24-48GB)
    cc_major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    use_compile = cc_major >= 8
    use_triton = cc_major >= 8
    eff_bs = min(args.batch_size, 8) if vram_gb < 20.0 else (max(args.batch_size, 32) if vram_gb >= 40.0 else args.batch_size)
    print(f"  GPU capability SM{cc_major}x ({vram_gb:.1f} GB VRAM) -> compile={use_compile}, triton={use_triton}, bs={eff_bs}", flush=True)

    t_load = time.monotonic()
    ls_nets = load_letterseg_detectors(letterseg_dir=str(work_dir / "models"), device=device)
    base_model, _ = load_model_or_soup(mpaths["base"], device=device, yarn_base_grid=32)
    base_run = torch.compile(base_model, mode="default") if use_compile else base_model
    wide_model, _ = load_model_or_soup(mpaths["wide"], device=device, yarn_base_grid=32)
    wide_run = torch.compile(wide_model, mode="default") if use_compile else wide_model
    argus_model = load_argus_v3(mpaths["argus"][0], device=device)
    print(f"  Models loaded & wrapped in {time.monotonic()-t_load:.1f}s", flush=True)

    n_ok, n_skip, n_err = 0, 0, 0
    t_shard0 = time.monotonic()

    for idx_i, seg in enumerate(my_segs, 1):
        sid, gid = seg["scroll"], seg["gid"]
        seg_label = f"{sid}_{gid}"
        s3_seg_prefix = f"{args.out_prefix.rstrip('/')}/segments/{sid}/{gid}"
        sum_key = f"{s3_seg_prefix}/summary.json"
        if not args.force and s3_exists(s3, args.bucket, sum_key):
            n_skip += 1
            print(f"[{idx_i}/{len(my_segs)}] [SKIP EXISTS] {sid}/{gid}", flush=True)
            continue

        t0 = time.monotonic()
        seg_dir = work_dir / f"seg_{sid}_{gid}"
        seg_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{idx_i}/{len(my_segs)}] === Decoding {sid}/{gid} ===", flush=True)
        try:
            vol_khw, valid_hw, src_meta = _resample_zarr_volume_to_96um(
                seg["path"],
                pitch_um=float(seg["pitch_um"]),
                level=int(seg["level"]),
                z_stride=int(seg["z_stride"]),
                max_canvas_px=args.max_canvas_px,
            )
            z_mid = max(0, (vol_khw.shape[0] - 16) // 2)
            best_z0, best_order, depth_records = depth_range_and_polarity_scan(
                vol_khw, valid_hw, base_run, argus_model, ls_nets,
                depth_step=args.depth_step, max_probes=args.max_probes, use_triton=use_triton, device=device,
            )
            z_flip = (best_order == "down")
            ct_16hw = np.ascontiguousarray(vol_khw[best_z0 : best_z0 + 16])
            valid_hw = valid_hw & (ct_16hw.max(axis=0) > 5)
            del vol_khw

            t_b = time.monotonic()
            p_base, n_base = infer_seamless_256(
                base_run, ct_16hw, crop_size=384, margin=48, stride=args.stride_ours,
                tta=args.tta, batch_size=eff_bs, mask_hw=valid_hw, z_flip=z_flip,
                use_triton=use_triton, device=device,
            )
            p_base = np.nan_to_num(p_base, nan=0.0)
            p_base[~valid_hw] = 0.0

            t_w = time.monotonic()
            p_wide, n_wide = infer_seamless_256(
                wide_run, ct_16hw, crop_size=384, margin=48, stride=args.stride_ours,
                tta=args.tta, batch_size=eff_bs, mask_hw=valid_hw, z_flip=z_flip,
                use_triton=use_triton, device=device,
            )
            p_wide = np.nan_to_num(p_wide, nan=0.0)
            p_wide[~valid_hw] = 0.0
            p_ours = 0.5 * p_wide + 0.5 * p_base
            del p_wide, p_base

            t_a = time.monotonic()
            p_argus = infer_argus_v3(
                argus_model, ct_16hw, tile=256, stride=args.stride_argus,
                tta=args.tta, batch_size=max(args.batch_size, 24), z_flip=z_flip,
                valid_hw=valid_hw, device=device,
            )
            p_ens = 0.5 * p_ours + 0.5 * p_argus
            t_inf_end = time.monotonic()

            met = {
                "ours": score_full_map_letterseg(p_ours, valid_hw, ls_nets, device=device),
                "argus": score_full_map_letterseg(p_argus, valid_hw, ls_nets, device=device),
                "ensemble": score_full_map_letterseg(p_ens, valid_hw, ls_nets, device=device),
            }

            _save_preview_jpg(p_ours, seg_dir / "ours.jpg", max_dim=6144)
            _save_preview_jpg(p_argus, seg_dir / "argus.jpg", max_dim=6144)
            _save_preview_jpg(p_ens, seg_dir / "ensemble.jpg", max_dim=6144)
            render_comparison_panel(
                ct_16hw[7], valid_hw, p_ours, p_argus, p_ens, met,
                title=f"{seg_label} (PROD_ALL_SCROLLS, z0={best_z0} {(best_z0-z_mid)*9.6:+.0f}um, order={best_order}, tta={args.tta})",
                out_fp=seg_dir / "comparison_panel.jpg",
                ours_label="Ours (PROD 17.8M+10.4M)",
            )
            if args.save_npz:
                np.savez_compressed(
                    seg_dir / "maps_u8.npz",
                    ours=np.clip(p_ours * 255.0 + 0.5, 0, 255).astype(np.uint8),
                    argus=np.clip(p_argus * 255.0 + 0.5, 0, 255).astype(np.uint8),
                    ensemble=np.clip(p_ens * 255.0 + 0.5, 0, 255).astype(np.uint8),
                    valid=valid_hw.astype(np.uint8),
                )

            summary = {
                "scroll": sid,
                "gid": gid,
                "segment": seg_label,
                "status": "OK",
                "model_mode": "PROD_ALL_SCROLLS",
                "tta": args.tta,
                "max_canvas_px": args.max_canvas_px,
                "source_meta": src_meta,
                "depth_selection": {
                    "best_z0": int(best_z0),
                    "offset_um": round((best_z0 - z_mid) * 9.6, 1),
                    "best_order": best_order,
                    "records": depth_records,
                },
                "timing_s": {
                    "base": round(t_w - t_b, 1),
                    "wide": round(t_a - t_w, 1),
                    "argus": round(t_inf_end - t_a, 1),
                    "total": round(time.monotonic() - t0, 1),
                },
                "metrics": met,
            }
            (seg_dir / "summary.json").write_text(json.dumps(summary, indent=2))

            # Upload artifacts to S3 (STANDARD_IA for large archive .npz; Standard for small JPEGs/JSON)
            for fn, ia in (
                ("ours.jpg", False),
                ("argus.jpg", False),
                ("ensemble.jpg", False),
                ("comparison_panel.jpg", False),
                ("maps_u8.npz", True),
                ("summary.json", False),
            ):
                fp = seg_dir / fn
                if fp.exists():
                    upload_file_tiered(s3, fp, args.bucket, f"{s3_seg_prefix}/{fn}", ia_if_large=ia)

            print(
                f"  [DONE {sid}/{gid}] {summary['timing_s']['total']}s | z0={best_z0} ({best_order}) | "
                f"Ours LS={met['ours']['ls_mean']:+.3f} (max={met['ours']['ls_max']:+.3f}) | "
                f"Argus LS={met['argus']['ls_mean']:+.3f} | Ens LS={met['ensemble']['ls_mean']:+.3f} (max={met['ensemble']['ls_max']:+.3f})",
                flush=True,
            )
            n_ok += 1
        except Exception as e:
            n_err += 1
            err_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            print(f"  [ERROR {sid}/{gid}] {err_msg}", flush=True)
            err_fp = seg_dir / "error.json"
            err_fp.write_text(json.dumps({"scroll": sid, "gid": gid, "status": "ERROR", "error": str(e)}, indent=2))
            upload_file_tiered(s3, err_fp, args.bucket, f"{s3_seg_prefix}/error.json", ia_if_large=False)
        finally:
            # Clean local scratch for this segment so ephemeral disk stays tiny
            for fp in seg_dir.glob("*"):
                fp.unlink(missing_ok=True)
            seg_dir.rmdir()
            gc.collect()
            torch.cuda.empty_cache()

    print(
        f"\n=== SHARD {shard_idx}/{num_shards} COMPLETE in {(time.monotonic()-t_shard0)/60:.1f} min | "
        f"ok={n_ok}, skipped={n_skip}, errors={n_err} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
