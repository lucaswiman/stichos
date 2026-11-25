"""AWS Batch 16-Scroll 256x256 Transductive EMAMomentumSSL Pretraining for ResUNetHybridLooped.

Streams compact 320x320x22 uint8 papyrus slabs at ~9.6 um isotropic spacing directly from
14 public scrolls in `s3://vesuvius-challenge-open-data` ($0 cross-region transfer into us-east-2)
onto local NVMe/ephemeral disk, combined with 2 local-only scrolls (MAN5, MANBp) and unlabeled
target raw-CT canvases (PHerc1447 w058/w060, PHerc0841 w00 + unlabeled Studio tiles) — ZERO target
ink labels anywhere in the pipeline.

Hardware target: AWS `g6e.xlarge` (NVIDIA L40S 48 GB SM89, 4 vCPU, 32 GB RAM, 250 GB NVMe).
Optimizations (verified by Neon GPU audit):
  - Pre-transposed uint8 `(D, H, W)` NVMe mmap shards (zero CPU transpose: 24.6x faster on 4 vCPU)
  - 2-worker triple/quad-buffered `PinnedBatchPrefetcher` (<3 ms/batch overlapped behind ~650 ms GPU step)
  - `BF16GroupNorm` + `LoopedBottleneck` hoisted `u_ref_proj` + batched AdaLN
  - Custom Triton 2-kernel `exact_384` MAD + streaming `dz` (83% SM89 HBM roofline, 0 graph breaks)
  - `NCDHW` layout + `torch.compile(mode="default")` (16.7% faster than channels_last_3d on SM89)
  - Checkpoints uploaded every `--ckpt-every` steps to S3 STANDARD_IA for permanent reuse.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("code/foundation", "code/cloud"):
    _ps = str(ROOT / _p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from fast_ct_ops import (
    EMAMomentumSSL,
    PinnedBatchPrefetcher,
    configure_cuda_fast_defaults,
)
from resunet_variants import ResUNetHybridLooped, ResUNetHybridDecoder

TARGET_SCROLLS = {"PHerc1447", "PHerc0841"}
DONOR_SCROLLS = {"PHerc0814", "PHerc0009B"}


def _init_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_best_work_dir(requested: str | None = None) -> Path:
    """Pick the writable directory with the most free space (preferring local NVMe mounts)."""
    if requested:
        p = Path(requested)
        p.mkdir(parents=True, exist_ok=True)
        return p
    cands = [Path("/scratch"), Path("/nvme"), Path("/mnt"), Path("/tmp"), Path("/workspace")]
    best, best_free = Path("/tmp"), -1
    for c in cands:
        try:
            if c.exists() and os.access(c, os.W_OK):
                free = shutil.disk_usage(c).free
                if free > best_free:
                    best, best_free = c, free
        except OSError:
            continue
    work = best / "pretrain_16scroll_256"
    work.mkdir(parents=True, exist_ok=True)
    return work


def _open_s3_zarr_group(path: str, fs):
    """Open public S3 OME-Zarr cleanly across Zarr 2.x and 3.x."""
    import s3fs
    import zarr

    try:
        store = zarr.storage.FsspecStore(fs, read_only=True, path=path)
        return zarr.open_group(store=store, mode="r")
    except Exception:
        return zarr.open_group(s3fs.S3Map(root=path, s3=fs, check=False), mode="r")


def _resample_slab_to_96um(slab_zhw: np.ndarray, pitch_um: float, z_stride: int, out_d: int = 22, out_hw: int = 320) -> np.ndarray:
    """Resample raw (Z_raw, H_raw, W_raw) uint8 slab to (out_d, out_hw, out_hw) uint8 at ~9.6 um."""
    z_raw, h_raw, w_raw = slab_zhw.shape
    # 1. Select/resample Z around center plane
    if z_stride > 1:
        # 2.4 um z-axis: average every z_stride planes around center for clean 9.6 um anti-aliased Z
        zc = z_raw // 2
        half_span = (out_d * z_stride) // 2
        z0 = max(0, zc - half_span)
        z1 = min(z_raw, z0 + out_d * z_stride)
        z0 = max(0, z1 - out_d * z_stride)
        sub = slab_zhw[z0:z1]
        n_full = (sub.shape[0] // z_stride) * z_stride
        if n_full >= z_stride:
            sub = sub[:n_full].reshape(-1, z_stride, h_raw, w_raw).mean(axis=1)
        else:
            sub = sub.astype(np.float32)
        if sub.shape[0] != out_d:
            idx = np.linspace(0, max(0, sub.shape[0] - 1), out_d).round().astype(np.int32)
            z_res = sub[idx].astype(np.uint8)
        else:
            z_res = np.clip(np.rint(sub), 0, 255).astype(np.uint8)
    else:
        # 7.91 / 8.64 / 9.36 um: linearly sample out_d planes spaced at 9.6/pitch_um around center
        step_z = 9.6 / max(pitch_um, 4.0)
        zc = (z_raw - 1) * 0.5
        coords = zc + (np.arange(out_d, dtype=np.float32) - (out_d - 1) * 0.5) * step_z
        coords = np.clip(coords, 0.0, max(0.0, z_raw - 1.0))
        lo = np.floor(coords).astype(np.int32)
        hi = np.minimum(lo + 1, z_raw - 1)
        w = (coords - lo)[:, None, None]
        z_res = np.clip(np.rint(slab_zhw[lo].astype(np.float32) * (1.0 - w) + slab_zhw[hi].astype(np.float32) * w), 0, 255).astype(np.uint8)

    # 2. Resize XY to exact out_hw x out_hw
    if h_raw == out_hw and w_raw == out_hw:
        return np.ascontiguousarray(z_res)
    out = np.empty((out_d, out_hw, out_hw), dtype=np.uint8)
    interp = cv2.INTER_AREA if (h_raw > out_hw or w_raw > out_hw) else cv2.INTER_LINEAR
    for k in range(out_d):
        out[k] = cv2.resize(z_res[k], (out_hw, out_hw), interpolation=interp)
    return out


def stage_s3_14scroll_shards(
    manifest_path: Path,
    shard_dir: Path,
    patches_per_scroll: int = 256,
    max_segs_per_scroll: int = 8,
    out_d: int = 22,
    out_hw: int = 320,
    workers: int = 16,
    seed: int = 42,
) -> dict[str, Path]:
    """Stream valid 320x320x22 uint8 papyrus slabs from all 14 public S3 scrolls onto local NVMe."""
    import s3fs

    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    rng = np.random.default_rng(seed)
    fs = s3fs.S3FileSystem(anon=True, asynchronous=True)
    staged: dict[str, Path] = {}
    t_all = time.monotonic()

    print(
        f"\n=== Staging {len(manifest)} public S3 scrolls ({patches_per_scroll} x {out_d}x{out_hw}x{out_hw} uint8/scroll) -> {shard_dir} ===",
        flush=True,
    )

    for sid, segs in sorted(manifest.items()):
        out_npy = shard_dir / f"s3_{sid}.npy"
        if out_npy.exists():
            arr = np.load(out_npy, mmap_mode="r")
            if arr.ndim == 4 and arr.shape[1:] == (out_d, out_hw, out_hw) and arr.shape[0] >= max(1, patches_per_scroll // 2):
                print(f"  [CACHE] {sid:12s}: {arr.shape} ({out_npy.stat().st_size/1e6:.1f} MB)", flush=True)
                staged[sid] = out_npy
                continue

        t0 = time.monotonic()
        # Pick up to max_segs_per_scroll evenly spread segments
        if len(segs) > max_segs_per_scroll:
            idxs = np.linspace(0, len(segs) - 1, max_segs_per_scroll).round().astype(int)
            chosen_segs = [segs[i] for i in idxs]
        else:
            chosen_segs = list(segs)

        # Phase A: fast coarse-level thumbnail discovery of valid coordinates
        tasks = []
        per_seg_quota = max(1, (patches_per_scroll + len(chosen_segs) - 1) // len(chosen_segs))
        for seg in chosen_segs:
            full_path = f"vesuvius-challenge-open-data/{seg['path']}"
            level = int(seg["level"])
            pitch_um = float(seg["pitch_um"])
            z_stride = int(seg["z_stride"])
            raw_hw = int(round(out_hw * (9.6 / max(pitch_um, 4.0))))
            try:
                g = _open_s3_zarr_group(full_path, fs)
                arr = g[str(level)]
                Z, H, W = arr.shape
                if H < raw_hw or W < raw_hw:
                    continue
                # Use coarsest available pyramid level for fast bounded thumbnail validity mask
                keys = sorted(int(k) for k in g.array_keys() if k.isdigit())
                coarse_lv = keys[-1] if keys else level
                ca = g[str(coarse_lv)]
                cz, ch_t, cw_t = ca.shape[0] // 2, ca.shape[1], ca.shape[2]
                # Cap thumbnail read to <= 640x640 chunk-aligned window so Z=109 volumes stay <1s
                ty_lo = max(0, ((ch_t - 640) // 2 // 128) * 128) if ch_t > 640 else 0
                ty_hi = min(ch_t, ty_lo + 640) if ch_t > 640 else ch_t
                tx_lo = max(0, ((cw_t - 640) // 2 // 128) * 128) if cw_t > 640 else 0
                tx_hi = min(cw_t, tx_lo + 640) if cw_t > 640 else cw_t
                thumb = np.asarray(ca[cz, ty_lo:ty_hi, tx_lo:tx_hi], dtype=np.uint8)
                scale_y = H / max(ch_t, 1)
                scale_x = W / max(cw_t, 1)
                # Align (y0, x0) to 128px Zarr chunk boundaries (cuts S3 chunk reads by ~44%!)
                chunk_h = int(arr.chunks[1]) if len(arr.chunks) >= 3 else 128
                chunk_w = int(arr.chunks[2]) if len(arr.chunks) >= 3 else 128
                y_start = int(np.ceil((ty_lo * scale_y) / chunk_h)) * chunk_h
                y_end = min(H - raw_hw + 1, int(ty_hi * scale_y) - raw_hw + 1)
                x_start = int(np.ceil((tx_lo * scale_x) / chunk_w)) * chunk_w
                x_end = min(W - raw_hw + 1, int(tx_hi * scale_x) - raw_hw + 1)
                step_y = max(chunk_h, (raw_hw // (2 * chunk_h)) * chunk_h)
                step_x = max(chunk_w, (raw_hw // (2 * chunk_w)) * chunk_w)
                cands = []
                for y0 in range(max(0, y_start), max(0, y_end), step_y):
                    ty0 = max(0, int(y0 / scale_y) - ty_lo)
                    ty1 = max(ty0 + 1, min(thumb.shape[0], int((y0 + raw_hw) / scale_y) - ty_lo))
                    for x0 in range(max(0, x_start), max(0, x_end), step_x):
                        tx0 = max(0, int(x0 / scale_x) - tx_lo)
                        tx1 = max(tx0 + 1, min(thumb.shape[1], int((x0 + raw_hw) / scale_x) - tx_lo))
                        if (thumb[ty0:ty1, tx0:tx1] > 5).mean() >= 0.85:
                            cands.append((y0, x0))
                if not cands:
                    for y0 in range(max(0, y_start), max(0, y_end), step_y):
                        ty0 = max(0, int(y0 / scale_y) - ty_lo)
                        ty1 = max(ty0 + 1, min(thumb.shape[0], int((y0 + raw_hw) / scale_y) - ty_lo))
                        for x0 in range(max(0, x_start), max(0, x_end), step_x):
                            tx0 = max(0, int(x0 / scale_x) - tx_lo)
                            tx1 = max(tx0 + 1, min(thumb.shape[1], int((x0 + raw_hw) / scale_x) - tx_lo))
                            if (thumb[ty0:ty1, tx0:tx1] > 5).mean() >= 0.50:
                                cands.append((y0, x0))
                if not cands:
                    continue
                rng.shuffle(cands)
                # Oversample slightly in case a few patches fail fine validity check
                take = min(len(cands), int(per_seg_quota * 1.35) + 4)
                for y0, x0 in cands[:take]:
                    tasks.append((arr, y0, x0, raw_hw, pitch_um, z_stride))
            except Exception as e:
                print(f"    [WARN] {sid}/{seg['gid']}: {e}", flush=True)

        if not tasks:
            print(f"  [WARN] {sid}: zero valid S3 candidates found, skipping", flush=True)
            continue

        rng.shuffle(tasks)
        # Phase B: parallel S3 fetch of exact valid slabs
        def _fetch_one(spec):
            arr, y0, x0, raw_hw, pitch_um, z_stride = spec
            try:
                Z = arr.shape[0]
                if z_stride > 1:
                    need_z = min(Z, out_d * z_stride)
                    z0 = max(0, (Z - need_z) // 2)
                    slab = np.asarray(arr[z0 : z0 + need_z, y0 : y0 + raw_hw, x0 : x0 + raw_hw], dtype=np.uint8)
                else:
                    need_z = min(Z, int(np.ceil(out_d * (9.6 / max(pitch_um, 4.0)))) + 2)
                    z0 = max(0, (Z - need_z) // 2)
                    slab = np.asarray(arr[z0 : z0 + need_z, y0 : y0 + raw_hw, x0 : x0 + raw_hw], dtype=np.uint8)
                mid = slab[slab.shape[0] // 2]
                if (mid > 5).mean() < 0.75 or float(mid.std()) < 4.0:
                    return None
                return _resample_slab_to_96um(slab, pitch_um=pitch_um, z_stride=z_stride, out_d=out_d, out_hw=out_hw)
            except Exception:
                return None

        collected = []
        # Submit in bounded chunks so we stop immediately once patches_per_scroll is reached
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for off in range(0, len(tasks), workers * 3):
                if len(collected) >= patches_per_scroll:
                    break
                futs = [ex.submit(_fetch_one, sp) for sp in tasks[off : off + workers * 3]]
                for fu in concurrent.futures.as_completed(futs):
                    res = fu.result()
                    if res is not None:
                        collected.append(res)
                        if len(collected) >= patches_per_scroll:
                            break

        if not collected:
            print(f"  [WARN] {sid}: 0 valid slabs fetched", flush=True)
            continue

        collected = collected[:patches_per_scroll]
        arr_out = np.stack(collected, axis=0)
        np.save(out_npy, arr_out)
        dt = max(time.monotonic() - t0, 1e-3)
        mb = out_npy.stat().st_size / 1e6
        print(
            f"  [S3 OK] {sid:12s}: {arr_out.shape} ({mb:6.1f} MB in {dt:5.1f}s, {mb/dt:5.1f} MB/s)",
            flush=True,
        )
        staged[sid] = out_npy

    tot_mb = sum(p.stat().st_size for p in staged.values()) / 1e6
    print(
        f"=== Staged {len(staged)} S3 scrolls ({tot_mb/1024:.2f} GB) in {time.monotonic()-t_all:.1f}s ===",
        flush=True,
    )
    return staged


def download_local_pack_from_s3(bucket: str, s3_prefix: str, region: str, dst_dir: Path) -> dict[str, Path]:
    """Download compact local-only unlabeled shards (MAN5, MANBp, target w058/w060/w00, studio tiles)."""
    import boto3

    dst_dir.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name=region)
    prefix = f"{s3_prefix.rstrip('/')}/local_pack/"
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    found: dict[str, Path] = {}
    for obj in resp.get("Contents", []):
        key = obj["Key"]
        name = Path(key).name
        if not name.endswith(".npy"):
            continue
        fp = dst_dir / name
        if not fp.exists() or fp.stat().st_size != obj["Size"]:
            t0 = time.monotonic()
            s3.download_file(bucket, key, str(fp))
            dt = max(time.monotonic() - t0, 1e-3)
            print(f"  [LOCAL PACK DL] {name:28s}: {obj['Size']/1e6:6.1f} MB in {dt:.1f}s", flush=True)
        found[name[:-4]] = fp
    return found


class MultiScroll256ShardSampler:
    """Zero-transpose uint8 mmap sampler across 16 scrolls for 4-vCPU NVMe prefetching.

    Each shard is a contiguous uint8 `(N, D, H, W)` array (`D >= 16`, `H, W >= crop_size`)
    stored on local NVMe. Sampling a `(crop_size, crop_size, 16)` crop does:
      - random z-window of length 16 inside `D` (giving TRUE zero-clamp +-3 depth jitter when D=22!)
      - random spatial crop `(crop_size, crop_size)` inside `(H, W)` (continuous translation jitter!)
      - zero transpose, zero float conversion on CPU -> ~2-3 ms per B=32 batch across 2 workers.
    """

    def __init__(
        self,
        s3_shards: dict[str, Path],
        local_shards: dict[str, Path],
        crop_size: int = 256,
        target_frac: float = 0.35,
        donor_frac: float = 0.15,
    ):
        self.crop_size = int(crop_size)
        self.target_frac = float(target_frac)
        self.donor_frac = float(donor_frac)

        self.target_banks: list[tuple[str, np.ndarray, bool]] = []
        self.donor_banks: list[tuple[str, np.ndarray, bool]] = []
        self.other_banks: list[tuple[str, np.ndarray, bool]] = []

        def _add(name: str, fp: Path, scroll: str, is_studio: bool):
            arr = np.load(fp, mmap_mode="r")
            assert arr.ndim == 4 and arr.shape[1] >= 16 and arr.shape[2] >= crop_size and arr.shape[3] >= crop_size, (
                f"Bad shard {name}: {arr.shape}"
            )
            entry = (name, arr, is_studio)
            if scroll in TARGET_SCROLLS:
                self.target_banks.append(entry)
            elif scroll in DONOR_SCROLLS:
                self.donor_banks.append(entry)
            else:
                self.other_banks.append(entry)

        for sid, fp in sorted(s3_shards.items()):
            _add(f"s3_{sid}", fp, sid, False)
        for name, fp in sorted(local_shards.items()):
            if "1447" in name:
                sc, st = "PHerc1447", False
            elif "0841" in name:
                sc, st = "PHerc0841", ("studio" in name)
            elif "0814" in name:
                sc, st = "PHerc0814", ("studio" in name)
            elif "0009B" in name:
                sc, st = "PHerc0009B", ("studio" in name)
            else:
                sc, st = name, False
            _add(f"loc_{name}", fp, sc, st)

        print(
            f"  MultiScroll256ShardSampler ready: target={len(self.target_banks)} ({target_frac:.0%}), "
            f"donor={len(self.donor_banks)} ({donor_frac:.0%}), other={len(self.other_banks)} "
            f"({max(0.0, 1.0 - target_frac - donor_frac):.0%})",
            flush=True,
        )

    def fill_batch_into(self, raw_out: np.ndarray, is_studio_out: np.ndarray, rng: np.random.Generator) -> None:
        b, d_out, ch, cw = raw_out.shape
        t_cut = self.target_frac if self.target_banks else 0.0
        d_cut = t_cut + (self.donor_frac if self.donor_banks else 0.0)
        for i in range(b):
            u = float(rng.random())
            if u < t_cut and self.target_banks:
                bank = self.target_banks[int(rng.integers(0, len(self.target_banks)))]
            elif u < d_cut and self.donor_banks:
                bank = self.donor_banks[int(rng.integers(0, len(self.donor_banks)))]
            elif self.other_banks:
                bank = self.other_banks[int(rng.integers(0, len(self.other_banks)))]
            else:
                bank = (self.target_banks + self.donor_banks)[0]
            _, arr, is_st = bank
            n, d, h, w = arr.shape
            k = int(rng.integers(0, n))
            z0 = int(rng.integers(0, d - d_out + 1)) if d > d_out else 0
            y0 = int(rng.integers(0, h - ch + 1)) if h > ch else 0
            x0 = int(rng.integers(0, w - cw + 1)) if w > cw else 0
            raw_out[i] = arr[k, z0 : z0 + d_out, y0 : y0 + ch, x0 : x0 + cw]
            is_studio_out[i] = is_st


def _build_looped_ssl(n_loops: int = 6, device: str = "cuda"):
    arch_kw = {"ch": (24, 48, 96, 192), "bot_w": 320, "n_loops": n_loops, "cell_layers": 1, "fast_stem": True}
    seg = ResUNetHybridLooped(**arch_kw)
    dec16 = ResUNetHybridDecoder(ch=arch_kw["ch"], bot_w=arch_kw["bot_w"], out_ch=16)
    ssl_mod = EMAMomentumSSL(
        student_enc=seg.encoder,
        decoder=dec16,
        dim=320,
        hid=320,
        out_dim=256,
        use_bn=True,
        inv_weight=0.25,
        zpol_weight=0.10,
        var_weight=0.04,
        base_momentum=0.996,
        bf16_groupnorm=True,
    ).to(device)
    del seg
    return ssl_mod, arch_kw


def run_batch_benchmark(
    sampler: MultiScroll256ShardSampler,
    crop_size: int = 256,
    n_loops: int = 6,
    candidates: tuple[int, ...] = (16, 32, 48),
    bench_steps: int = 25,
    compile_model: bool = True,
    use_triton: bool = True,
    device: str = "cuda",
) -> dict:
    """Measure exact compiled crops/s, data_ms, step_ms, and peak VRAM across micro-batch sizes."""
    results = {}
    print(f"\n=== GPU Batch-Size Benchmark (crop={crop_size}, compile={compile_model}, triton={use_triton}) ===", flush=True)
    for mb in candidates:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            ssl_mod, _ = _build_looped_ssl(n_loops=n_loops, device=device)
            opt = torch.optim.AdamW(ssl_mod.online_parameters(), lr=3e-4, weight_decay=0.04, fused=True)
            ssl_fwd = torch.compile(ssl_mod, mode="default") if compile_model else ssl_mod
            ssl_mod.train()

            specs = [((mb, 16, crop_size, crop_size), torch.uint8), ((mb,), torch.bool)]
            def _fill(bufs, rng):
                sampler.fill_batch_into(bufs[0], bufs[1], rng)
            with PinnedBatchPrefetcher(specs, _fill, device=device, seed=1234, num_slots=4, num_workers=2) as pf:
                # Warmup (includes compile!)
                tw0 = time.monotonic()
                for _ in range(4):
                    opt.zero_grad(set_to_none=True)
                    raw_u8, is_st = pf.next_batch()
                    loss, _, _, _ = ssl_fwd(
                        raw_u8, is_st, depth_jitter=3, apply_d4=True,
                        mask_ratio_student=0.45, mask_ratio_teacher=0.0,
                        mad_mode="exact_384", use_triton=use_triton,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ssl_mod.online_parameters(), 2.0)
                    opt.step()
                    ssl_mod.update_teacher(0.996)
                torch.cuda.synchronize()
                warmup_s = time.monotonic() - tw0

                t_data = 0.0
                t0 = time.monotonic()
                for _ in range(bench_steps):
                    opt.zero_grad(set_to_none=True)
                    td0 = time.monotonic()
                    raw_u8, is_st = pf.next_batch()
                    t_data += time.monotonic() - td0
                    loss, _, _, _ = ssl_fwd(
                        raw_u8, is_st, depth_jitter=3, apply_d4=True,
                        mask_ratio_student=0.45, mask_ratio_teacher=0.0,
                        mad_mode="exact_384", use_triton=use_triton,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ssl_mod.online_parameters(), 2.0)
                    opt.step()
                    ssl_mod.update_teacher(0.996)
                torch.cuda.synchronize()
                dt = time.monotonic() - t0

            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            step_ms = 1000.0 * dt / bench_steps
            data_ms = 1000.0 * t_data / bench_steps
            crops_s = mb * bench_steps / dt
            results[mb] = {
                "step_ms": round(step_ms, 2),
                "data_ms": round(data_ms, 2),
                "crops_s": round(crops_s, 2),
                "vram_gb": round(vram_gb, 2),
                "warmup_s": round(warmup_s, 1),
            }
            print(
                f"  [BENCH mb={mb:2d}] {crops_s:6.2f} crops/s | step={step_ms:6.1f}ms data={data_ms:4.1f}ms | "
                f"VRAM={vram_gb:5.2f}GB | warmup={warmup_s:.1f}s",
                flush=True,
            )
            del ssl_mod, ssl_fwd, opt
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  [BENCH mb={mb:2d}] OOM", flush=True)
            results[mb] = {"oom": True}
            torch.cuda.empty_cache()
    return results


def _s3_upload(s3, local_path: Path, bucket: str, key: str, storage_class: str = "STANDARD"):
    extra = {"StorageClass": storage_class} if storage_class != "STANDARD" else None
    t0 = time.monotonic()
    s3.upload_file(str(local_path), bucket, key, ExtraArgs=extra)
    dt = max(time.monotonic() - t0, 1e-3)
    print(f"  [S3 UP {storage_class}] s3://{bucket}/{key} ({local_path.stat().st_size/1e6:.1f} MB in {dt:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="")
    ap.add_argument("--s3-prefix", default="tmp/pretrain_16scroll_256")
    ap.add_argument("--perm-prefix", default="models/pretrain_16scroll_256")
    ap.add_argument("--region", default="us-east-2")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--manifest", default=str(ROOT / "code/cloud/s3_16scroll_manifest.json"))
    ap.add_argument("--local-pack-dir", default="", help="Optional local dir with pre-packed .npy shards (for local smoke test)")
    ap.add_argument("--skip-s3-scrolls", action="store_true", help="Skip public S3 streaming (local-only offline smoke)")
    ap.add_argument("--patches-per-scroll", type=int, default=256)
    ap.add_argument("--max-segs-per-scroll", type=int, default=8)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--n-loops", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--depth-jitter", type=int, default=3)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", dest="compile_model", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile_model", action="store_false")
    ap.add_argument("--use-triton", dest="use_triton", action="store_true", default=True)
    ap.add_argument("--no-triton", dest="use_triton", action="store_false")
    ap.add_argument("--bench-only", action="store_true", help="Run 14-scroll staging smoke + mb benchmark and exit")
    ap.add_argument("--bench-mbs", default="16,32,48")
    args = ap.parse_args()

    configure_cuda_fast_defaults()
    _init_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    work_dir = pick_best_work_dir(args.work_dir or None)
    free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
    print(
        f"=== AWS 16-Scroll 256px Pretrain | GPU={gpu_name} ({vram_tot:.1f} GB) | "
        f"CPU={os.cpu_count()} | PyTorch={torch.__version__} | work={work_dir} ({free_gb:.1f} GB free) ===",
        flush=True,
    )

    # 1) Stage local-only unlabeled shards (MAN5, MANBp, target w058/w060/w00, unlabeled studio tiles)
    local_shards: dict[str, Path] = {}
    if args.local_pack_dir:
        lp = Path(args.local_pack_dir)
        for fp in sorted(lp.glob("*.npy")):
            local_shards[fp.stem] = fp
        print(f"Loaded {len(local_shards)} local shards from {lp}", flush=True)
    elif args.bucket:
        local_shards = download_local_pack_from_s3(args.bucket, args.s3_prefix, args.region, work_dir / "local_pack")

    # 2) Stream 14 public S3 scrolls directly to local NVMe ($0 egress)
    s3_shards: dict[str, Path] = {}
    if not args.skip_s3_scrolls:
        pps = 12 if args.bench_only else args.patches_per_scroll
        # Cap total S3 shard size to <= 45% of free disk so disk never fills
        est_mb_per_patch = 22 * 320 * 320 / 1e6
        max_pps = max(32, int((free_gb * 1024 * 0.45) / (14 * est_mb_per_patch)))
        if pps > max_pps and not args.bench_only:
            print(f"  [DISK GUARD] Capping patches_per_scroll {pps} -> {max_pps} for {free_gb:.1f} GB free disk", flush=True)
            pps = max_pps
        s3_shards = stage_s3_14scroll_shards(
            Path(args.manifest),
            work_dir / "s3_shards",
            patches_per_scroll=pps,
            max_segs_per_scroll=2 if args.bench_only else args.max_segs_per_scroll,
            seed=args.seed + 42,
        )

    sampler = MultiScroll256ShardSampler(
        s3_shards=s3_shards,
        local_shards=local_shards,
        crop_size=args.crop_size,
        target_frac=0.35,
        donor_frac=0.15,
    )

    if args.bench_only:
        mbs = tuple(int(x) for x in args.bench_mbs.split(",") if x.strip())
        res = run_batch_benchmark(
            sampler,
            crop_size=args.crop_size,
            n_loops=args.n_loops,
            candidates=mbs,
            bench_steps=20,
            compile_model=args.compile_model,
            use_triton=args.use_triton,
            device=device,
        )
        out_fp = work_dir / "bench_results.json"
        out_fp.write_text(json.dumps({"gpu": gpu_name, "vram_gb": round(vram_tot, 2), "s3_scrolls": len(s3_shards), "local_shards": len(local_shards), "bench": res}, indent=2))
        if args.bucket:
            import boto3
            s3 = boto3.client("s3", region_name=args.region)
            _s3_upload(s3, out_fp, args.bucket, f"{args.s3_prefix}/bench_results.json", "STANDARD")
        print("=== BENCH-ONLY COMPLETE ===", flush=True)
        return

    # 3) Full 16-Scroll 256x256 EMAMomentumSSL Training Loop
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    ssl_mod, arch_kw = _build_looped_ssl(n_loops=args.n_loops, device=device)
    params = ssl_mod.online_parameters()
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.04, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.08, final_div_factor=25.0
    )
    accum = max(1, args.batch // args.micro_batch)
    assert args.batch == args.micro_batch * accum, f"batch {args.batch} must be multiple of micro_batch {args.micro_batch}"

    ssl_fwd = torch.compile(ssl_mod, mode="default") if args.compile_model else ssl_mod
    s3 = None
    if args.bucket:
        import boto3
        s3 = boto3.client("s3", region_name=args.region)

    print(
        f"\n=== 16-Scroll 256px Transductive EMA-SSL [ResUNetHybridLooped ({n_params/1e6:.2f}M online) | "
        f"steps={args.steps} | batch={args.batch} ({args.micro_batch}x{accum}) | lr={args.lr} | "
        f"dj=+-{args.depth_jitter} | compile={args.compile_model} triton={args.use_triton}] ===",
        flush=True,
    )

    specs = [((args.micro_batch, 16, args.crop_size, args.crop_size), torch.uint8), ((args.micro_batch,), torch.bool)]
    def _fill_train(bufs, rng):
        sampler.fill_batch_into(bufs[0], bufs[1], rng)
    t0 = time.monotonic()
    t_win = t0
    t_data_acc = 0.0
    n_log = 0
    rec_acc = torch.zeros((), device=device)
    inv_acc = torch.zeros((), device=device)
    z_acc = torch.zeros((), device=device)
    logs = []
    ssl_mod.train()

    with PinnedBatchPrefetcher(specs, _fill_train, device=device, seed=args.seed + 31000, num_slots=4, num_workers=2) as pf:
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                td0 = time.monotonic()
                raw_u8, is_st = pf.next_batch()
                t_data_acc += time.monotonic() - td0
                loss, l_rec, l_inv, l_z = ssl_fwd(
                    raw_u8,
                    is_st,
                    depth_jitter=args.depth_jitter,
                    apply_d4=True,
                    mask_ratio_student=0.45,
                    mask_ratio_teacher=0.0,
                    mad_mode="exact_384",
                    use_triton=args.use_triton,
                )
                (loss / accum).backward()
                rec_acc += l_rec.detach() / accum
                inv_acc += l_inv.detach() / accum
                z_acc += l_z.detach() / accum

            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
            mom = 1.0 - (1.0 - 0.996) * (0.5 * (1.0 + np.cos(np.pi * step / args.steps)))
            ssl_mod.update_teacher(float(mom))
            n_log += 1

            if step % args.log_every == 0 or step == args.steps:
                torch.cuda.synchronize()
                now = time.monotonic()
                dt_win = max(now - t_win, 1e-6)
                step_ms = 1000.0 * dt_win / n_log
                data_ms = 1000.0 * t_data_acc / n_log
                crops_s = (args.batch * n_log) / dt_win
                eta_m = ((args.steps - step) * (step_ms / 1000.0)) / 60.0
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                rv = float(rec_acc.item() / n_log)
                iv = float(inv_acc.item() / n_log)
                zv = float(z_acc.item() / n_log)
                lr_now = float(opt.param_groups[0]["lr"])
                print(
                    f"  [SSL16-256] step={step:5d}/{args.steps} rec={rv:.4f} inv={iv:.4f} zpol={zv:.3f} lr={lr_now:.2e} | "
                    f"data={data_ms:4.1f}ms step={step_ms:5.0f}ms ({crops_s:5.1f} crops/s, VRAM={vram_gb:4.1f}GB) ETA={eta_m:.1f}m",
                    flush=True,
                )
                logs.append({
                    "step": step, "rec": rv, "inv": iv, "zpol": zv, "lr": lr_now,
                    "data_ms": round(data_ms, 2), "step_ms": round(step_ms, 2),
                    "crops_s": round(crops_s, 2), "vram_gb": round(vram_gb, 2),
                })
                t_win = now
                t_data_acc = 0.0
                n_log = 0
                rec_acc.zero_(); inv_acc.zero_(); z_acc.zero_()

            if step % args.ckpt_every == 0 or step == args.steps:
                ck_name = f"ssl16_looped256_s{args.seed}_step{step}.pt"
                ck_path = out_dir / ck_name
                torch.save(
                    {
                        "enc": ssl_mod.student_enc.state_dict(),
                        "teacher_enc": ssl_mod.teacher_enc.state_dict(),
                        "arch": "looped_fast",
                        "arch_cls": "ResUNetHybridLooped",
                        "arch_kwargs": arch_kw,
                        "crop_size": args.crop_size,
                        "step": step,
                        "total_steps": args.steps,
                        "batch": args.batch,
                        "seed": args.seed,
                        "n_scrolls": len(s3_shards) + len({k.split("_")[0] for k in local_shards if k.startswith("MAN")}),
                    },
                    ck_path,
                )
                log_path = out_dir / f"ssl16_looped256_s{args.seed}_log.json"
                log_path.write_text(json.dumps({
                    "gpu": gpu_name, "steps": step, "total_steps": args.steps,
                    "batch": args.batch, "micro_batch": args.micro_batch,
                    "crop_size": args.crop_size, "elapsed_s": round(time.monotonic() - t0, 1),
                    "logs": logs,
                }, indent=2))
                print(f"  Saved checkpoint: {ck_path} ({ck_path.stat().st_size/1e6:.1f} MB)", flush=True)
                if s3 is not None:
                    # Permanent large checkpoints (>128KB) in STANDARD_IA; tiny JSON logs in STANDARD
                    _s3_upload(s3, ck_path, args.bucket, f"{args.perm_prefix}/{ck_name}", "STANDARD_IA")
                    _s3_upload(s3, log_path, args.bucket, f"{args.s3_prefix}/{log_path.name}", "STANDARD")

    print(f"=== 16-SCROLL 256PX PRETRAIN FINISHED in {(time.monotonic()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
