"""CPU-only unit tests for `code/foundation/fast_ct_ops.py`.

Strictly runs on CPU (`CUDA_VISIBLE_DEVICES=""`) to verify exact/near-exact math,
shapes, gradients, edge cases, and prefetcher concurrency without touching GPUs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/foundation"))

from fast_ct_ops import (
    EMAMomentumSSL,
    FastDonorIndex,
    FastSSLBankSampler,
    PinnedBatchPrefetcher,
    apply_d4_symmetry,
    apply_depth_shift,
    apply_slice_dropout,
    augment_sft_batch_fast,
    augment_ssl_view_fast,
    central96_hardneg_bce_dice_fast,
    convert_encoder_channels_last_3d,
    foreach_ema_update,
    forward_encoder_bottleneck_only,
    make_central_surface_mask_fast,
    prepare_mad_dz_16_fast,
    _HAS_TRITON,
)
from h1_transductive_ssl import (
    central96_hardneg_bce_dice as ref_bce_dice,
    make_central_surface_mask_128 as ref_mask_128,
    prepare_mad_dz_16 as ref_mad_h1,
)
from resunet_hybrid_arch import ResUNetHybridDecoder, ResUNetHybridEncoder


def ref_mad_384(raw_b16hw: torch.Tensor, stride: int = 4) -> torch.Tensor:
    """Exact copy of resunet_384_wholeletter.prepare_mad_dz_16 (avoids heavy imports)."""
    b = raw_b16hw.shape[0]
    x = raw_b16hw.float().clamp(0.0, 255.0)
    sub = x[:, :, ::stride, ::stride].reshape(b, -1)
    lo = torch.quantile(sub, 0.01, dim=1).view(b, 1, 1, 1)
    hi = torch.quantile(sub, 0.99, dim=1).view(b, 1, 1, 1)
    v = x.clamp(min=lo, max=hi)
    sub_v = v[:, :, ::stride, ::stride].reshape(b, -1)
    med = sub_v.median(dim=1).values.view(b, 1, 1, 1)
    mad = (sub_v - med.view(b, 1)).abs().median(dim=1).values.view(b, 1, 1, 1) * 1.4826
    fallback = sub_v.std(dim=1).view(b, 1, 1, 1).clamp_min(1.0)
    scale = torch.where(mad > 1.0, mad, fallback)
    ch0 = ((v - med) / scale).clamp(-6.0, 6.0)
    padded = torch.cat((v[:, :1], v, v[:, -1:]), dim=1)
    ch1 = ((padded[:, 2:] - padded[:, :-2]) / (2.0 * scale)).clamp(-4.0, 4.0)
    return torch.stack((ch0, ch1), dim=1)


def _load_real_ct_sample(n_crops: int = 8) -> torch.Tensor:
    rng = np.random.default_rng(7)
    crops = []
    for fp in (
        ROOT / "data/pherc1447_ymn_w058/ct96.npy",
        ROOT / "data/pherc0841_w00/ct96.npy",
    ):
        if fp.exists():
            ct = np.load(fp, mmap_mode="r")
            h, w, _ = ct.shape
            for _ in range(n_crops // 2):
                y = int(rng.integers(64, h - 64))
                x = int(rng.integers(64, w - 64))
                crops.append(np.asarray(ct[y - 64 : y + 64, x - 64 : x + 64], dtype=np.uint8).transpose(2, 0, 1))
    if not crops:
        return torch.randint(0, 256, (n_crops, 16, 128, 128), dtype=torch.uint8)
    return torch.from_numpy(np.stack(crops))


def test_prepare_mad_dz_16_fast():
    print("[1/7] Testing prepare_mad_dz_16_fast modes + edge cases...")
    ct_u8 = _load_real_ct_sample(8)
    ct_f = ct_u8.float()

    y_ref_384 = ref_mad_384(ct_f)
    y_ref_h1 = ref_mad_h1(ct_f)

    # strided_384 must match resunet_384_wholeletter.prepare_mad_dz_16 to machine precision!
    y_s384 = prepare_mad_dz_16_fast(ct_f, mode="strided_384", stride=4)
    assert y_s384.shape == (8, 2, 16, 128, 128)
    assert torch.allclose(y_s384, y_ref_384, atol=1e-5, rtol=1e-5), (
        f"strided_384 max diff={(y_s384 - y_ref_384).abs().max():.6f}"
    )

    # exact_384 (256-bin histogram) matches full-volume exact 384 (stride=1) to near-zero error!
    y_ref_384_full = ref_mad_384(ct_f, stride=1)
    y_e384 = prepare_mad_dz_16_fast(ct_f, mode="exact_384", use_triton=False)
    mae_full = (y_e384 - y_ref_384_full).abs().mean().item()
    max_full = (y_e384 - y_ref_384_full).abs().max().item()
    mae_sub4 = (y_e384 - y_ref_384).abs().mean().item()
    corr_sub4 = torch.corrcoef(torch.stack([y_e384.flatten(), y_ref_384.flatten()]))[0, 1].item()
    print(f"    exact_384 vs full(stride=1): MAE={mae_full:.6f}, max={max_full:.6f} | vs sub4: MAE={mae_sub4:.5f}, r={corr_sub4:.6f}")
    assert mae_full < 1e-4 and mae_sub4 < 0.02 and corr_sub4 > 0.995

    # strided_h1 vs ref_h1 (note: ref_h1 uses iterated 1D median whereas strided_h1 uses true 3D median)
    y_sh1 = prepare_mad_dz_16_fast(ct_f, mode="strided_h1", stride=4)
    mae_ch1 = (y_sh1[:, 1] - y_ref_h1[:, 1]).abs().mean().item()
    r_ch0 = torch.corrcoef(torch.stack([y_sh1[:, 0].flatten(), y_ref_h1[:, 0].flatten()]))[0, 1].item()
    r_ch1 = torch.corrcoef(torch.stack([y_sh1[:, 1].flatten(), y_ref_h1[:, 1].flatten()]))[0, 1].item()
    print(f"    strided_h1 vs ref_h1: ch0_r={r_ch0:.6f}, ch1_MAE={mae_ch1:.5f}, ch1_r={r_ch1:.6f}")
    assert r_ch0 > 0.98 and r_ch1 > 0.999 and mae_ch1 < 0.01

    # winsor_zscore
    y_win = prepare_mad_dz_16_fast(ct_f, mode="winsor_zscore")
    assert y_win.shape == (8, 2, 16, 128, 128) and torch.isfinite(y_win).all()

    # Edge cases: constant zero volume, constant 255 volume, uint8 input
    const_vol = torch.zeros((2, 16, 128, 128), dtype=torch.uint8)
    const_vol[1] = 255
    for mode in ("strided_h1", "exact_384", "strided_384", "winsor_zscore"):
        out = prepare_mad_dz_16_fast(const_vol, mode=mode, use_triton=False)
        assert out.shape == (2, 2, 16, 128, 128)
        assert torch.isfinite(out).all(), f"Non-finite output on constant volume for mode={mode}"
        assert out.abs().max().item() < 1e-5, f"Constant volume should yield 0, got max={out.abs().max()}"
    print("    PASSED!")


def test_vectorized_augmentations():
    print("[2/7] Testing D4 symmetry, depth shift, slice dropout, SSL & SFT augmentations...")
    # Verify D4 hits all 8 distinct dihedral symmetries of an asymmetric 4x4 pattern
    pat = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4).expand(2000, 1, 4, 4).clone()
    g = torch.Generator().manual_seed(42)
    sym = apply_d4_symmetry(pat, generator=g)
    unique_pats = {tuple(sym[i, 0].flatten().tolist()) for i in range(2000)}
    assert len(unique_pats) == 8, f"Expected all 8 D4 symmetries, got {len(unique_pats)}"

    # Verify depth shift exact match with loop reference
    x = torch.arange(4 * 16 * 8 * 8, dtype=torch.float32).reshape(4, 16, 8, 8)
    shifts = torch.tensor([-4, 0, 2, 4])
    y_fast = apply_depth_shift(x, shifts=shifts)
    zb = torch.arange(16)
    y_ref = torch.stack([x[i, (zb + int(shifts[i])).clamp(0, 15)] for i in range(4)])
    assert torch.equal(y_fast, y_ref)

    # Verify slice dropout modifies ONLY interior planes to exact neighbor mean
    x_sd = torch.randn(32, 16, 16, 16)
    y_sd = apply_slice_dropout(x_sd, drop_prob=1.0, generator=torch.Generator().manual_seed(1))
    assert torch.equal(y_sd[:, 0], x_sd[:, 0]) and torch.equal(y_sd[:, -1], x_sd[:, -1])
    for i in range(32):
        changed_z = [z for z in range(1, 15) if not torch.allclose(y_sd[i, z], x_sd[i, z])]
        assert len(changed_z) == 1, f"Expected 1 dropped slice, got {changed_z}"
        zi = changed_z[0]
        assert torch.allclose(y_sd[i, zi], 0.5 * (x_sd[i, zi - 1] + x_sd[i, zi + 1]), atol=1e-6)

    # SSL view augmentation shapes & bounds
    raw_u8 = torch.randint(0, 256, (4, 16, 128, 128), dtype=torch.uint8)
    v = augment_ssl_view_fast(raw_u8, depth_jitter=4, generator=torch.Generator().manual_seed(2))
    assert v.shape == (4, 16, 128, 128) and v.dtype == torch.float32
    assert v.min().item() >= 0.0 and v.max().item() <= 255.0 and torch.isfinite(v).all()

    # SFT batch augmentation (augment=True & augment=False)
    raw192 = torch.randint(0, 256, (4, 16, 192, 192), dtype=torch.uint8)
    lab192 = torch.randint(0, 3, (4, 192, 192), dtype=torch.uint8)
    for aug in (True, False):
        xb, yb = augment_sft_batch_fast(raw192, lab192, augment=aug, depth_jitter=4, mad_mode="strided_h1", use_triton=False)
        assert xb.shape == (4, 2, 16, 128, 128) and xb.dtype == torch.float32
        assert yb.shape == (4, 128, 128) and yb.dtype == torch.long
        assert set(yb.unique().tolist()).issubset({0, 1, 2})
        assert torch.isfinite(xb).all()
    print("    PASSED!")


def test_central_surface_mask():
    print("[3/7] Testing vectorized make_central_surface_mask_fast vs loop reference...")
    b = 64
    m_fast = make_central_surface_mask_fast(b, "cpu", ratio=0.45, generator=torch.Generator().manual_seed(0))
    m_ref = ref_mask_128(b, "cpu", ratio=0.45)
    assert m_fast.shape == (b, 1, 16, 128, 128)
    assert m_fast[:, :, :4].sum().item() == 0.0
    assert m_fast[:, :, 12:].sum().item() == 0.0
    cov_fast = m_fast[:, 0, 4].mean(dim=(-2, -1))
    cov_ref = m_ref[:, 0, 4].mean(dim=(-2, -1))
    print(f"    coverage mean/std: fast={cov_fast.mean():.4f}±{cov_fast.std():.4f} vs ref={cov_ref.mean():.4f}±{cov_ref.std():.4f}")
    assert abs(cov_fast.mean().item() - cov_ref.mean().item()) < 0.03
    # Zero ratio edge case
    m_zero = make_central_surface_mask_fast(4, "cpu", ratio=0.0)
    assert m_zero.sum().item() == 0.0
    print("    PASSED!")


def test_central96_loss_exact_equivalence():
    print("[4/7] Testing central96_hardneg_bce_dice_fast exact value & gradient equivalence...")
    torch.manual_seed(0)
    logits = torch.randn(8, 128, 128, requires_grad=True)
    labels = torch.randint(0, 3, (8, 128, 128))

    l_ref = ref_bce_dice(logits, labels)
    g_ref = torch.autograd.grad(l_ref, logits)[0]

    l_fast = central96_hardneg_bce_dice_fast(logits, labels)
    g_fast = torch.autograd.grad(l_fast, logits)[0]

    assert torch.allclose(l_ref, l_fast, atol=1e-6, rtol=1e-6), f"loss diff={(l_ref-l_fast).abs()}"
    assert torch.allclose(g_ref, g_fast, atol=1e-6, rtol=1e-6), f"grad max diff={(g_ref-g_fast).abs().max()}"

    # Edge case: zero supervised pixels (labels all 0)
    z_labels = torch.zeros(4, 128, 128, dtype=torch.long)
    z_logits = torch.randn(4, 128, 128, requires_grad=True)
    l_z_ref = ref_bce_dice(z_logits, z_labels)
    l_z_fast = central96_hardneg_bce_dice_fast(z_logits, z_labels)
    assert torch.allclose(l_z_ref, l_z_fast, atol=1e-7)
    g_z = torch.autograd.grad(l_z_fast, z_logits)[0]
    assert torch.isfinite(g_z).all() and g_z.abs().max().item() == 0.0
    print("    PASSED!")


def test_bottleneck_only_and_ema_ssl():
    print("[5/7] Testing forward_encoder_bottleneck_only & EMAMomentumSSL end-to-end on CPU...")
    # Small channels for fast CPU verification while testing exact ResUNetHybrid architecture!
    ch = (8, 16, 32, 64)
    enc = ResUNetHybridEncoder(ch=ch, bot_w=64, use_attn=True, attn_layers=1, heads=4).eval()
    x = torch.randn(2, 2, 16, 64, 64)
    with torch.no_grad():
        _, _, _, u3_full = enc(x)
        u3_bot = forward_encoder_bottleneck_only(enc, x)
    assert torch.allclose(u3_full, u3_bot, atol=1e-6), f"bottleneck diff={(u3_full-u3_bot).abs().max()}"

    # Full EMAMomentumSSL train step (128x128x16 with tiny channels for fast CPU test)
    enc_s = ResUNetHybridEncoder(ch=ch, bot_w=64, use_attn=True, attn_layers=1, heads=4)
    dec_s = ResUNetHybridDecoder(ch=ch, bot_w=64, out_ch=16)
    ssl = EMAMomentumSSL(enc_s, dec_s, dim=64, hid=64, out_dim=32, use_bn=True)
    opt = torch.optim.AdamW(ssl.online_parameters(), lr=1e-3)

    raw = torch.randint(0, 256, (4, 16, 128, 128), dtype=torch.uint8)
    is_st = torch.tensor([True, False, True, False])

    loss, l_rec, l_inv, l_z = ssl(raw, is_st, depth_jitter=4, mad_mode="strided_h1", use_triton=False, use_bf16=False)
    assert torch.isfinite(loss) and torch.isfinite(l_rec) and torch.isfinite(l_inv) and torch.isfinite(l_z)
    opt.zero_grad(set_to_none=True)
    loss.backward()

    # Student must receive gradients; teacher must NOT receive gradients!
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ssl.student_enc.parameters())
    assert all(p.grad is None for p in ssl.teacher_enc.parameters())
    assert all(p.grad is None for p in ssl.teacher_proj.parameters())

    # Step + EMA update must move teacher smoothly toward student
    w_t_before = next(ssl.teacher_enc.parameters()).detach().clone()
    opt.step()
    mom = ssl.update_teacher(step=1, total_steps=100)
    w_t_after = next(ssl.teacher_enc.parameters()).detach().clone()
    w_s_after = next(ssl.student_enc.parameters()).detach().clone()
    expected = w_t_before * mom + w_s_after * (1.0 - mom)
    assert torch.allclose(w_t_after, expected, atol=1e-6)

    # All-False is_studio edge case (must yield exact l_z == 0.0, zero crash)
    loss0, _, _, l_z0 = ssl(raw, torch.zeros(4, dtype=torch.bool), depth_jitter=2, use_triton=False, use_bf16=False)
    assert torch.isfinite(loss0) and l_z0.item() == 0.0

    # 256x256x16 crop-size SSL forward + backward check (no 128px hardcoding!)
    raw256 = torch.randint(0, 256, (2, 16, 256, 256), dtype=torch.uint8)
    is_st2 = torch.tensor([True, False])
    loss256, l_rec256, l_inv256, l_z256 = ssl(
        raw256, is_st2, depth_jitter=3, mask_ratio_teacher=0.15, mad_mode="strided_h1", use_triton=False, use_bf16=False
    )
    assert torch.isfinite(loss256) and torch.isfinite(l_rec256) and torch.isfinite(l_inv256) and torch.isfinite(l_z256)
    opt.zero_grad(set_to_none=True)
    loss256.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ssl.student_enc.parameters())

    # Verify BF16GroupNorm keeps exact state_dict compatibility with nn.GroupNorm
    fresh_enc = ResUNetHybridEncoder(ch=ch, bot_w=64, use_attn=True, attn_layers=1, heads=4)
    fresh_enc.load_state_dict(ssl.student_enc.state_dict(), strict=True)

    # channels_last_3d helper works on CPU too
    convert_encoder_channels_last_3d(enc_s)
    print("    PASSED!")


def test_prefetcher_and_indexers():
    print("[6/7] Testing FastDonorIndex, FastSSLBankSampler, and PinnedBatchPrefetcher (CPU)...")
    # Synthetic donor tiles matching load_all_donor_tiles_with_bare schema
    rng = np.random.default_rng(123)
    items = []
    for i in range(12):
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[128:384, 128:384] = 1
        is_bare = i % 4 == 0
        if not is_bare:
            mask[200:300, 200:300] = 2
        items.append({
            "scroll": "PHerc0814" if i % 2 == 0 else "PHerc0009B",
            "ct": rng.integers(0, 256, size=(16, 512, 512), dtype=np.uint8),
            "mask": mask,
            "is_bare": is_bare,
        })

    donor_idx = FastDonorIndex(items)
    specs = [((8, 16, 192, 192), torch.uint8), ((8, 192, 192), torch.uint8)]
    with PinnedBatchPrefetcher(
        specs,
        fill_fn=lambda arrs, r: donor_idx.fill_batch_into(arrs[0], arrs[1], r, augment=True, bare_frac=0.25),
        device="cpu",
        seed=42,
        num_slots=3,
    ) as pf:
        for _ in range(10):
            raw192, lab192 = pf.next_batch()
            assert raw192.shape == (8, 16, 192, 192) and raw192.dtype == torch.uint8
            assert lab192.shape == (8, 192, 192) and lab192.dtype == torch.uint8

    # Mock TransductiveSSLBank128 (both (H,W,16) legacy and (16,H,W) zero-transpose canvases)
    class MockBank:
        target_frac = 0.5
        target_canvases = [
            ("t0_hwc", rng.integers(0, 256, size=(384, 384, 16), dtype=np.uint8), np.array([[192, 192]], dtype=np.int32)),
            ("t1_chw", rng.integers(0, 256, size=(16, 384, 384), dtype=np.uint8), np.array([[192, 192]], dtype=np.int32)),
        ]
        other_canvases = [("o0_chw", rng.integers(0, 256, size=(16, 384, 384), dtype=np.uint8), np.array([[192, 192]], dtype=np.int32))]
        studio_by_scroll = {"PHerc0841": [rng.integers(0, 256, size=(16, 512, 512), dtype=np.uint8)]}
        target_sources = [("tcanvas", 0), ("tcanvas", 1), ("studio", "PHerc0841")]
        other_sources = [("ocanvas", 0)]

    ssl_sampler = FastSSLBankSampler(MockBank())
    for crop_sz, n_workers in ((128, 1), (256, 3)):
        ssl_specs = [((4, 16, crop_sz, crop_sz), torch.uint8), ((4,), torch.bool)]
        with PinnedBatchPrefetcher(
            ssl_specs,
            fill_fn=lambda arrs, r: ssl_sampler.fill_batch_into(arrs[0], arrs[1], r),
            device="cpu",
            seed=7,
            num_slots=4,
            num_workers=n_workers,
        ) as pf:
            for _ in range(8):
                raw_b, is_st = pf.next_batch()
                assert raw_b.shape == (4, 16, crop_sz, crop_sz) and raw_b.dtype == torch.uint8
                assert is_st.shape == (4,) and is_st.dtype == torch.bool
    print("    PASSED!")


def test_triton_kernel_import_and_cpu_speed():
    print("[7/7] Checking Triton kernel definitions & CPU micro-timings...")
    print(f"    _HAS_TRITON={_HAS_TRITON}")
    if _HAS_TRITON:
        import fast_ct_ops
        assert hasattr(fast_ct_ops, "_triton_hist256_kernel")
        assert hasattr(fast_ct_ops, "_triton_norm_dz_kernel")

    # Quick CPU-only sanity timing comparison (NOT GPU timings!)
    ct = torch.randint(0, 256, (16, 16, 128, 128), dtype=torch.uint8).float()
    t0 = time.monotonic()
    _ = ref_mad_h1(ct)
    dt_ref = (time.monotonic() - t0) * 1000
    t0 = time.monotonic()
    _ = prepare_mad_dz_16_fast(ct, mode="strided_h1", use_triton=False)
    dt_fast = (time.monotonic() - t0) * 1000
    t0 = time.monotonic()
    _ = prepare_mad_dz_16_fast(ct, mode="exact_384", use_triton=False)
    dt_hist = (time.monotonic() - t0) * 1000
    print(f"    CPU timing (B=16): ref_h1={dt_ref:.1f}ms, strided_h1={dt_fast:.1f}ms ({dt_ref/max(1e-3,dt_fast):.1f}x), exact_384_hist={dt_hist:.1f}ms")
    print("    PASSED!")


if __name__ == "__main__":
    assert not torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES='' to enforce CPU-only tests!"
    test_prepare_mad_dz_16_fast()
    test_vectorized_augmentations()
    test_central_surface_mask()
    test_central96_loss_exact_equivalence()
    test_bottleneck_only_and_ema_ssl()
    test_prefetcher_and_indexers()
    test_triton_kernel_import_and_cpu_speed()
    print("\nALL 7 CPU UNIT TEST SUITES PASSED!")
