"""Quick 2-minute GPU micro-benchmark of the Neon 3-agent optimization stack.

Measures:
  1. Custom Triton 2-kernel exact 3D MAD+dz vs PyTorch fast vs legacy eager (exactness + ms).
  2. Fast EMA-SSL step throughput for `base`, `deep` (fast_stem=True), `looped` (6x), `looped_fast` (6x).
  3. Fast compiled SFT step throughput for `base`, `deep`, `looped`, `looped_fast`.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/foundation"))

from fast_ct_ops import (
    EMAMomentumSSL,
    augment_sft_batch_fast,
    central96_hardneg_bce_dice_fast,
    configure_cuda_fast_defaults,
    prepare_mad_dz_16_fast,
    prepare_mad_dz_16_triton,
)
from h1_transductive_fast import build_arch


def bench_mad(bs=32, iters=50):
    print(f"\n--- 1. MAD+dz Normalization Microbenchmark (B={bs}, 16x128x128) ---", flush=True)
    x = torch.randint(20, 210, (bs, 16, 128, 128), device="cuda", dtype=torch.uint8).float()
    ref_384 = prepare_mad_dz_16_fast(x, mode="exact_384", use_triton=False)
    try:
        tri_384 = prepare_mad_dz_16_triton(x, compat="384")
        diff = (ref_384 - tri_384).abs()
        print(f"  Triton vs exact_384 CPU/PyTorch: mae={diff.mean().item():.2e}, max={diff.max().item():.2e}", flush=True)
        has_triton = True
    except Exception as e:
        print(f"  Triton failed ({e}); falling back to PyTorch Inductor", flush=True)
        has_triton = False

    def _time(name, fn):
        for _ in range(10):
            _ = fn(x)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for _ in range(iters):
            _ = fn(x)
        torch.cuda.synchronize()
        ms = (time.monotonic() - t0) / iters * 1000.0
        print(f"  {name:34s}: {ms:6.2f} ms/batch", flush=True)

    _time("strided_384 (eager)", lambda t: prepare_mad_dz_16_fast(t, mode="strided_384", use_triton=False))
    _time("exact_384 (PyTorch hist eager)", lambda t: prepare_mad_dz_16_fast(t, mode="exact_384", use_triton=False))
    if has_triton:
        _time("exact_384 (Triton 2-kernel)", lambda t: prepare_mad_dz_16_triton(t, compat="384"))


def bench_arch_train(arch, mb=16, accum=2, iters=20, compile_m=True, use_triton=True):
    seg, dec16, cls_name, _ = build_arch(arch, n_loops=6)
    seg = seg.cuda()
    n_p = sum(p.numel() for p in seg.parameters()) / 1e6

    # SFT timing
    opt = torch.optim.AdamW(seg.parameters(), lr=3e-4, fused=True)
    fwd = torch.compile(seg, mode="default") if compile_m else seg
    r192 = torch.randint(20, 210, (mb, 16, 192, 192), device="cuda", dtype=torch.uint8)
    l192 = torch.randint(0, 3, (mb, 192, 192), device="cuda", dtype=torch.uint8)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            xb, yb = augment_sft_batch_fast(r192, l192, augment=True, depth_jitter=3, mad_mode="exact_384", use_triton=use_triton)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd(xb)
            (central96_hardneg_bce_dice_fast(lg.float(), yb) / accum).backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.monotonic()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            xb, yb = augment_sft_batch_fast(r192, l192, augment=True, depth_jitter=3, mad_mode="exact_384", use_triton=use_triton)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd(xb)
            (central96_hardneg_bce_dice_fast(lg.float(), yb) / accum).backward()
        opt.step()
    torch.cuda.synchronize()
    sft_ms = (time.monotonic() - t0) / iters * 1000.0
    sft_vram = torch.cuda.max_memory_allocated() / 1e6
    del opt, fwd
    torch.cuda.empty_cache()

    # EMA-SSL timing
    ssl_mod = EMAMomentumSSL(seg.encoder, dec16, dim=320, hid=320, out_dim=256).cuda()
    opt = torch.optim.AdamW(ssl_mod.online_parameters(), lr=3e-4, fused=True)
    sfwd = torch.compile(ssl_mod, mode="default") if compile_m else ssl_mod
    raw = torch.randint(20, 210, (mb, 16, 128, 128), device="cuda", dtype=torch.uint8)
    is_st = torch.rand(mb, device="cuda") < 0.3
    torch.cuda.reset_peak_memory_stats()
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            l, _, _, _ = sfwd(raw, is_st, depth_jitter=3, mad_mode="exact_384", use_triton=use_triton)
            (l / accum).backward()
        opt.step()
        ssl_mod.update_teacher(momentum=0.996)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            l, _, _, _ = sfwd(raw, is_st, depth_jitter=3, mad_mode="exact_384", use_triton=use_triton)
            (l / accum).backward()
        opt.step()
        ssl_mod.update_teacher(momentum=0.996)
    torch.cuda.synchronize()
    ssl_ms = (time.monotonic() - t0) / iters * 1000.0
    ssl_vram = torch.cuda.max_memory_allocated() / 1e6
    bs = mb * accum
    print(
        f"  [{arch:11s} | {n_p:5.2f}M] SFT: {sft_ms:6.1f} ms/step ({bs/(sft_ms/1000):5.1f} crops/s, {sft_vram:5.0f}MB) | "
        f"EMA-SSL: {ssl_ms:6.1f} ms/step ({bs/(ssl_ms/1000):5.1f} crops/s, {ssl_vram:5.0f}MB)",
        flush=True,
    )
    del seg, dec16, ssl_mod, opt, sfwd
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--no-triton", action="store_true")
    args = ap.parse_args()
    configure_cuda_fast_defaults()
    print(f"GPU: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}, batch={args.mb*args.accum} ({args.mb}x{args.accum})", flush=True)
    bench_mad(bs=args.mb * args.accum)
    print(f"\n--- 2. Compiled SFT & EMA-SSL Throughput Across Architectures ---", flush=True)
    for arch in ("base", "looped_fast", "looped", "deep"):
        bench_arch_train(arch, mb=args.mb, accum=args.accum, iters=args.iters, compile_m=True, use_triton=not args.no_triton)


if __name__ == "__main__":
    main()
