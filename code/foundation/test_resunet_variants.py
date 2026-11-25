"""CPU-only verification, analytical FLOPs/memory-traffic breakdown, and compile checks
for `code/foundation/resunet_variants.py` vs baseline `ResUNetHybridSeg`.

Runs strictly on CPU (`device='cpu'`) so it never touches active GPU jobs.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/foundation"))

from resunet_hybrid_arch import ResUNetHybridDecoder, ResUNetHybridSeg
from resunet_variants import (
    ResUNetHybridDeep,
    ResUNetHybridDeepDecoder,
    ResUNetHybridDeepEncoder,
    ResUNetHybridLooped,
    ResUNetHybridLoopedEncoder,
)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def profile_macs_and_traffic(model: nn.Module, x: torch.Tensor, bytes_per_elem: int = 2) -> dict:
    """Exact hook-based MACs (1 MAC = 2 FLOPs) & activation R/W memory traffic per stage.

    Captures Conv3d, Conv2d, Linear, GroupNorm, LayerNorm, RMSNorm, plus explicit SDPA
    attention MACs (`2 * B * N^2 * D`) and attention score memory traffic.
    """
    model.eval()
    stage_macs: dict[str, int] = defaultdict(int)
    stage_bytes: dict[str, int] = defaultdict(int)
    hooks = []

    def stage_of(name: str) -> str:
        parts = name.split(".")
        if len(parts) >= 2 and parts[0] == "encoder":
            if parts[1] in ("e0", "s0_z", "s0_p"):
                return "enc_e0"
            if parts[1] in ("e1", "s1_z", "s1_p"):
                return "enc_e1"
            if parts[1] in ("e2", "s2_z", "s2_p"):
                return "enc_e2"
            if parts[1] == "e3":
                return "enc_e3"
            return "bottleneck"
        if len(parts) >= 2 and parts[0] == "decoder":
            return f"dec_{parts[1]}"
        return parts[0]

    def make_hook(name: str):
        st = stage_of(name)

        def hook(mod: nn.Module, inp, out):
            x_in = inp[0]
            y = out if isinstance(out, torch.Tensor) else out[0]
            if isinstance(mod, (nn.Conv3d, nn.Conv2d)):
                # out: (B, Cout, ...), weight: (Cout, Cin/groups, *k)
                out_spatial = y.numel() // (y.shape[0] * y.shape[1])
                kernel_ops = mod.weight[0].numel()
                macs = y.shape[0] * y.shape[1] * out_spatial * kernel_ops
                stage_macs[st] += macs
                stage_bytes[st] += (x_in.numel() + y.numel()) * bytes_per_elem
            elif isinstance(mod, nn.Linear):
                n_vec = x_in.numel() // mod.in_features
                macs = n_vec * mod.in_features * mod.out_features
                stage_macs[st] += macs
                stage_bytes[st] += (x_in.numel() + y.numel()) * bytes_per_elem
            elif isinstance(mod, (nn.GroupNorm, nn.LayerNorm, nn.RMSNorm)):
                stage_bytes[st] += (x_in.numel() + y.numel()) * bytes_per_elem
            # Account for SDPA inside attention blocks (`2 * B * N^2 * D` MACs)
            if mod.__class__.__name__ in ("RoPESwiGLUBlock", "RoPESwiGLUBlockLS", "AdaLNLoopedRoPESwiGLUBlock"):
                b, n, d = x_in.shape
                stage_macs[st] += 2 * b * n * n * d
                # Q, K, V read + O write inside fused FlashAttention/SDPA
                stage_bytes[st] += (4 * b * n * d) * bytes_per_elem

        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv3d, nn.Conv2d, nn.Linear, nn.GroupNorm, nn.LayerNorm, nn.RMSNorm)) or (
            mod.__class__.__name__ in ("RoPESwiGLUBlock", "RoPESwiGLUBlockLS", "AdaLNLoopedRoPESwiGLUBlock")
        ):
            hooks.append(mod.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        _ = model(x)

    for h in hooks:
        h.remove()

    total_macs = sum(stage_macs.values())
    total_bytes = sum(stage_bytes.values())
    return {
        "total_gmacs": total_macs / 1e9,
        "total_gflops": 2.0 * total_macs / 1e9,
        "total_mb_bf16": total_bytes / (1024**2),
        "stage_gmacs": {k: v / 1e9 for k, v in sorted(stage_macs.items())},
        "stage_mb_bf16": {k: v / (1024**2) for k, v in sorted(stage_bytes.items())},
    }


def verify_model(name: str, model: nn.Module, shapes: list[tuple[int, int]]):
    model.train()
    n_params = count_params(model)
    print(f"\n=== Verifying {name} ({n_params / 1e6:.3f}M params) ===")

    for h, w in shapes:
        x = torch.randn(2, 2, 16, h, w, requires_grad=True)
        # 1) Encoder/decoder SSL interface check
        s0, s1, s2, u3 = model.encoder(x)
        c0, c1, c2, c3 = model.encoder.ch
        bot_w = model.encoder.bot_w
        assert s0.shape == (2, c1, h, w), f"s0 shape mismatch: {s0.shape}"
        assert s1.shape == (2, c2, h // 2, w // 2), f"s1 shape mismatch: {s1.shape}"
        assert s2.shape == (2, c3, h // 4, w // 4), f"s2 shape mismatch: {s2.shape}"
        assert u3.shape == (2, bot_w, h // 8, w // 8), f"u3 shape mismatch: {u3.shape}"

        # 2) Full forward + backward finite gradient check
        model.zero_grad(set_to_none=True)
        y = model(x)
        assert y.shape == (2, h, w), f"output shape mismatch: {y.shape}"
        assert torch.isfinite(y).all(), "non-finite forward output"
        loss = y.pow(2).mean()
        loss.backward()

        missing_grad = []
        non_finite = []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                missing_grad.append(pname)
            elif not torch.isfinite(p.grad).all():
                non_finite.append(pname)
        assert not missing_grad, f"{name} missing grads on: {missing_grad[:5]}"
        assert not non_finite, f"{name} non-finite grads on: {non_finite[:5]}"
        assert x.grad is not None and torch.isfinite(x.grad).all(), "input grad invalid"
        print(
            f"  [OK] (B=2, 16x{h}x{w}) -> y={tuple(y.shape)}, "
            f"skips=({tuple(s0.shape)}, {tuple(s1.shape)}, {tuple(s2.shape)}, {tuple(u3.shape)}), "
            f"all {sum(1 for _ in model.parameters())} param tensors have finite grads"
        )


def verify_ssl_compatibility():
    print("\n=== Verifying SSL Decoder Compatibility (out_ch=16 / out_ch=20) ===")
    x = torch.randn(2, 2, 16, 128, 128)
    for label, enc, dec in [
        ("DeepEnc + DeepDec(out_ch=16)", ResUNetHybridDeepEncoder(), ResUNetHybridDeepDecoder(out_ch=16)),
        ("DeepEnc + BaseDec(out_ch=20)", ResUNetHybridDeepEncoder(), ResUNetHybridDecoder(out_ch=20)),
        ("LoopedEnc + BaseDec(out_ch=16)", ResUNetHybridLoopedEncoder(), ResUNetHybridDecoder(out_ch=16)),
    ]:
        out = dec(*enc(x))
        assert out.shape[0] == 2 and out.shape[2:] == (128, 128) and torch.isfinite(out).all()
        print(f"  [OK] {label} -> {tuple(out.shape)}")


def verify_looped_extras():
    print("\n=== Verifying Looped Extras (Truncated BPTT, Dynamic n_loops, Baseline Warm-Start) ===")
    # 1) Truncated BPTT check
    m_tbptt = ResUNetHybridLooped(n_loops=6, bptt_steps=3)
    x = torch.randn(2, 2, 16, 128, 128, requires_grad=True)
    y = m_tbptt(x)
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    # Steps 0..2 ran in no_grad so only steps 3..5 got step_emb grads; verify non-zero grads on cell & encoder
    assert m_tbptt.encoder.e0[0].weight.grad.abs().sum() > 0
    assert m_tbptt.encoder.looped_bot.in_proj.weight.grad.abs().sum() > 0
    print("  [OK] Truncated BPTT (n_loops=6, bptt_steps=3) preserves finite encoder + bottleneck grads")

    # 2) Dynamic n_loops extrapolation at inference (including n_loops > max_loops=16)
    m_loop = ResUNetHybridLooped(n_loops=6)
    m_loop.eval()
    with torch.no_grad():
        for k in (1, 4, 6, 8, 18):
            yk = m_loop(x.detach(), n_loops=k)
            assert yk.shape == (2, 128, 128) and torch.isfinite(yk).all()
    print("  [OK] Dynamic test-time n_loops in {1, 4, 6, 8, 18} works cleanly")

    # 3) Partial warm-start from baseline ResUNetHybridSeg checkpoint
    base = ResUNetHybridSeg()
    loop = ResUNetHybridLooped(fast_stem=False)
    incompatible = loop.load_state_dict(base.state_dict(), strict=False)
    # Every conv encoder/decoder key should match; only bottleneck keys differ
    unexpected = [k for k in incompatible.unexpected_keys if not k.startswith("encoder.bot_")]
    missing = [k for k in incompatible.missing_keys if not k.startswith("encoder.looped_bot.")]
    assert not unexpected, f"Unexpected non-bottleneck keys: {unexpected}"
    assert not missing, f"Missing non-bottleneck keys: {missing}"
    loaded_params = sum(
        p.numel() for k, p in loop.named_parameters() if k not in incompatible.missing_keys
    )
    print(
        f"  [OK] Baseline warm-start transfers {loaded_params / 1e6:.2f}M / {count_params(loop) / 1e6:.2f}M "
        f"params ({100.0 * loaded_params / count_params(loop):.1f}%) cleanly"
    )


def verify_torch_compile():
    print("\n=== Verifying torch.compile (fullgraph=True, eager backend on CPU) ===")
    x = torch.randn(2, 2, 16, 128, 128)
    for label, m in [
        ("ResUNetHybridDeep(fast_stem=True)", ResUNetHybridDeep(fast_stem=True)),
        ("ResUNetHybridLooped(n_loops=6)", ResUNetHybridLooped(n_loops=6)),
        ("ResUNetHybridLooped(n_loops=6, bptt_steps=3)", ResUNetHybridLooped(n_loops=6, bptt_steps=3)),
    ]:
        m.train()
        # fullgraph=True strictly proves zero Dynamo graph breaks!
        compiled = torch.compile(m, backend="eager", fullgraph=True)
        y = compiled(x)
        y.pow(2).mean().backward()
        assert y.shape == (2, 128, 128) and torch.isfinite(y).all()
        print(f"  [OK] {label}: torch.compile(fullgraph=True) passed with 0 graph breaks")


def run_analytical_comparison():
    print("\n=== Analytical FLOPs (B=1, 16x128x128) & bf16 Activation Traffic Breakdown ===")
    x128 = torch.randn(1, 2, 16, 128, 128)
    models = [
        ("Baseline ResUNetHybridSeg", ResUNetHybridSeg()),
        ("Deep (fast_stem=False, std e0)", ResUNetHybridDeep(fast_stem=False)),
        ("Deep (stem_mode='2p1d')", ResUNetHybridDeep(stem_mode="2p1d")),
        ("Deep (fast_stem=True, default)", ResUNetHybridDeep(fast_stem=True)),
        ("Looped (1x6, std e0, default)", ResUNetHybridLooped(n_loops=6, cell_layers=1, fast_stem=False)),
        ("Looped (1x6, fast_stem=True)", ResUNetHybridLooped(n_loops=6, cell_layers=1, fast_stem=True)),
        ("Looped (2x3, std e0)", ResUNetHybridLooped(n_loops=3, cell_layers=2, fast_stem=False)),
    ]

    results = []
    for label, m in models:
        prof = profile_macs_and_traffic(m, x128, bytes_per_elem=2)
        results.append((label, count_params(m), prof))

    base_gflops = results[0][2]["total_gflops"]
    base_mb = results[0][2]["total_mb_bf16"]

    hdr = f"{'Model':<34} | {'Params':>8} | {'GFLOPs':>8} | {'vs Base':>8} | {'e0 GFLOPs':>9} | {'Bot GFLOPs':>10} | {'Act MB':>7} | {'e0 Act%':>7}"
    print(hdr)
    print("-" * len(hdr))
    for label, n_p, prof in results:
        gf = prof["total_gflops"]
        e0_gf = 2.0 * prof["stage_gmacs"].get("enc_e0", 0.0)
        bot_gf = 2.0 * prof["stage_gmacs"].get("bottleneck", 0.0)
        mb = prof["total_mb_bf16"]
        e0_mb_pct = 100.0 * prof["stage_mb_bf16"].get("enc_e0", 0.0) / mb
        print(
            f"{label:<34} | {n_p / 1e6:7.2f}M | {gf:8.2f} | {gf / base_gflops:7.2f}x | "
            f"{e0_gf:9.2f} | {bot_gf:10.2f} | {mb:7.1f} | {e0_mb_pct:6.1f}%"
        )

    print("\n--- Stage-by-stage GFLOPs & bf16 Activation Traffic (MB) for key models ---")
    for idx in (0, 1, 3, 4):
        label, _, prof = results[idx]
        print(f"\n{label} (total {prof['total_gflops']:.2f} GFLOPs, {prof['total_mb_bf16']:.1f} MB):")
        for st in ("enc_e0", "enc_e1", "enc_e2", "enc_e3", "bottleneck", "dec_d2", "dec_d1", "dec_d0", "dec_head"):
            gf = 2.0 * prof["stage_gmacs"].get(st, 0.0)
            mb = prof["stage_mb_bf16"].get(st, 0.0)
            print(
                f"  {st:<11}: {gf:6.2f} GFLOPs ({100 * gf / prof['total_gflops']:4.1f}%) | "
                f"{mb:6.1f} MB ({100 * mb / prof['total_mb_bf16']:4.1f}%)"
            )

    # Also check 256x256 scaling for Baseline vs Deep(fast_stem) vs Looped
    print("\n--- Resolution scaling check at B=1, 16x256x256 ---")
    x256 = torch.randn(1, 2, 16, 256, 256)
    base256 = profile_macs_and_traffic(models[0][1], x256)["total_gflops"]
    for idx in (0, 3, 4):
        label, n_p, _ = results[idx]
        p256 = profile_macs_and_traffic(models[idx][1], x256)
        print(
            f"  {label:<34}: {p256['total_gflops']:7.2f} GFLOPs ({p256['total_gflops'] / base256:.2f}x base), "
            f"bot={2.0 * p256['stage_gmacs']['bottleneck']:.2f} GFLOPs, act={p256['total_mb_bf16']:.1f} MB"
        )


if __name__ == "__main__":
    torch.manual_seed(42)
    verify_model("Baseline ResUNetHybridSeg", ResUNetHybridSeg(), [(128, 128), (256, 256)])
    verify_model("ResUNetHybridDeep(fast_stem=True)", ResUNetHybridDeep(fast_stem=True), [(128, 128), (256, 256)])
    verify_model("ResUNetHybridDeep(fast_stem=False)", ResUNetHybridDeep(fast_stem=False), [(128, 128)])
    verify_model("ResUNetHybridDeep(stem_mode='2p1d')", ResUNetHybridDeep(stem_mode="2p1d"), [(128, 128)])
    verify_model("ResUNetHybridLooped(n_loops=6, cell_layers=1)", ResUNetHybridLooped(n_loops=6, cell_layers=1), [(128, 128), (256, 256)])
    verify_model("ResUNetHybridLooped(n_loops=3, cell_layers=2)", ResUNetHybridLooped(n_loops=3, cell_layers=2), [(128, 128)])
    verify_ssl_compatibility()
    verify_looped_extras()
    verify_torch_compile()
    run_analytical_comparison()
    print("\nALL CPU VERIFICATION CHECKS PASSED!")
