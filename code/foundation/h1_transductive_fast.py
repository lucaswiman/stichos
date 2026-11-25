"""Ultra-fast Transductive Multi-Scroll 3D SSL + SFT trainer supporting Deep & Middle-Looped variants.

Combines all verified optimizations from the 3-agent Neon optimization sprint:
  1. Custom Triton 2-kernel exact 3D median-MAD + streaming dz (`fast_ct_ops.prepare_mad_dz_16_fast`
     with `mode="exact_384"`, fixing the +42% train/eval normalization mismatch bug!).
  2. Triple-buffered pinned uint8 `PinnedBatchPrefetcher` + vectorized GPU D4/depth-shift/slice-drop
     (`data_ms < 1ms`).
  3. `EMAMomentumSSL` (BYOL/I-JEPA-style 1-view-grad EMA teacher with bottleneck-only teacher forward:
     -31% FLOPs, -45% VRAM vs 2-view SimSiam backprop).
  4. Zero per-step CUDA syncs (sync/log only every N steps), `cudnn.benchmark=True`, `AdamW(fused=True)`,
     `foreach_ema_update`, and `torch.compile(mode="default")` (0 graph breaks).
  5. Architecture variants (`--arch`):
       - `base`        : ResUNetHybridSeg (11.23M)
       - `deep`        : ResUNetHybridDeep(fast_stem=True) (19.55M, 6x RoPE-SwiGLU + deeper 3D/2D)
       - `looped`      : ResUNetHybridLooped(n_loops=6, fast_stem=False) (10.46M, 6x middle loop)
       - `looped_fast` : ResUNetHybridLooped(n_loops=6, fast_stem=True)  (10.43M, 0.84x baseline FLOPs)
  6. Fast GPU-resident locked evaluation via `code/foundation/fast_locked_eval.py`.
"""

import argparse
import copy
import json
import os
import random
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
    augment_sft_batch_fast,
    central96_hardneg_bce_dice_fast,
    configure_cuda_fast_defaults,
    foreach_ema_update,
)
from resunet_hybrid_arch import ResUNetHybridDecoder, ResUNetHybridSeg
from resunet_variants import (
    ResUNetHybridDeep,
    ResUNetHybridDeepDecoder,
    ResUNetHybridLooped,
)

OUT = ROOT / "outputs/foundation/h1_transductive_fast"
STUDIO = ROOT / "data/studio-training-data/donor-studio-resunet-scratch-20260926/prepared"
TRAIN_SCROLLS = ("PHerc0814", "PHerc0009B")

TARGET_CANVASES = [
    ("PHerc1447_w062", ROOT / "data/pherc1447_w062/ct96.npy", ROOT / "data/pherc1447_w062/valid96.npy"),
    ("PHerc1447_0702", ROOT / "data/pherc1447_0702/ct96.npy", ROOT / "data/pherc1447_0702/valid96.npy"),
    ("PHerc1447_w058_ct", ROOT / "data/pherc1447_ymn_w058/ct96.npy", ROOT / "data/pherc1447_ymn_w058/valid96.npy"),
    ("PHerc1447_w060_ct", ROOT / "data/pherc1447_ymn_w060/ct96.npy", ROOT / "data/pherc1447_ymn_w060/valid96.npy"),
    ("PHerc0841_w00_ct", ROOT / "data/pherc0841_w00/ct96.npy", ROOT / "data/pherc0841_w00/valid96.npy"),
]

OTHER_CANVASES = [
    ("PHerc0139", ROOT / "data/pherc0139_w034/ct96.npy", ROOT / "data/pherc0139_w034/valid96.npy"),
    ("PHerc0172", ROOT / "data/pherc0172_seg4/ct96.npy", ROOT / "data/pherc0172_seg4/valid96.npy"),
    ("PHerc0211", ROOT / "data/pherc0211_lines123/ct96.npy", ROOT / "data/pherc0211_lines123/valid96.npy"),
    ("PHerc0343", ROOT / "data/pherc0343_w047/ct96.npy", ROOT / "data/pherc0343_w047/valid96.npy"),
    ("MAN5", ROOT / "data/man5_MAN5_025901/ct96.npy", ROOT / "data/man5_MAN5_025901/valid96.npy"),
    ("MANbp_w0", ROOT / "data/manbp_w0_010446/ct96.npy", ROOT / "data/manbp_w0_010446/valid96.npy"),
    ("MANbp_w3", ROOT / "data/manbp_w3_211706/ct96.npy", ROOT / "data/manbp_w3_211706/valid96.npy"),
    ("MANbp_w4", ROOT / "data/manbp_w4/ct96.npy", ROOT / "data/manbp_w4/valid96.npy"),
]


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def _init_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_arch(arch: str, n_loops: int = 6):
    """Build (seg_model, ssl_decoder_16ch, arch_class_name, arch_kwargs)."""
    if arch == "base":
        kw = {"ch": (24, 48, 96, 192), "bot_w": 320, "use_attn": True, "attn_layers": 2, "heads": 8}
        seg = ResUNetHybridSeg(**kw)
        dec16 = ResUNetHybridDecoder(ch=kw["ch"], bot_w=kw["bot_w"], out_ch=16)
        return seg, dec16, "ResUNetHybridSeg", kw
    if arch == "deep":
        kw = {"ch": (24, 48, 96, 192), "bot_w": 320, "enc_depths": (1, 3, 3, 3), "dec_depths": (3, 3, 2), "attn_layers": 6, "fast_stem": True}
        seg = ResUNetHybridDeep(**kw)
        dec16 = ResUNetHybridDeepDecoder(ch=kw["ch"], bot_w=kw["bot_w"], dec_depths=kw["dec_depths"], out_ch=16)
        return seg, dec16, "ResUNetHybridDeep", kw
    if arch == "looped":
        kw = {"ch": (24, 48, 96, 192), "bot_w": 320, "n_loops": n_loops, "cell_layers": 1, "fast_stem": False}
        seg = ResUNetHybridLooped(**kw)
        dec16 = ResUNetHybridDecoder(ch=kw["ch"], bot_w=kw["bot_w"], out_ch=16)
        return seg, dec16, "ResUNetHybridLooped", kw
    if arch == "looped_fast":
        kw = {"ch": (24, 48, 96, 192), "bot_w": 320, "n_loops": n_loops, "cell_layers": 1, "fast_stem": True}
        seg = ResUNetHybridLooped(**kw)
        dec16 = ResUNetHybridDecoder(ch=kw["ch"], bot_w=kw["bot_w"], out_ch=16)
        return seg, dec16, "ResUNetHybridLooped", kw
    raise ValueError(f"Unknown arch: {arch}")


def _load_canvas_entry(name, ct_fp, val_fp):
    if not ct_fp.exists():
        return None
    ct = np.load(ct_fp, mmap_mode="r")
    h, w, _ = ct.shape
    va = (np.load(val_fp) > 0) if val_fp.exists() else (np.asarray(ct[:, :, 7]) > 5)
    centers = []
    for y in range(64, h - 64, 64):
        for x in range(64, w - 64, 64):
            if va[y - 64 : y + 64 : 8, x - 64 : x + 64 : 8].mean() >= 0.85:
                centers.append((y, x))
    if not centers:
        return None
    print(f"  SSL canvas {name:18s}: shape={ct.shape}, anchors={len(centers):,}", flush=True)
    return (name, ct, np.asarray(centers, dtype=np.int32))


class TransductiveSSLBank128Fast:
    """10-scroll transductive raw-CT bank (50% target PHerc1447+0841, 50% 8 other scrolls; zero labels)."""

    def __init__(self, max_studio_per_scroll=1000, target_frac=0.50, ssl_pack=None, donor_pack=None):
        self.target_frac = float(target_frac)
        if ssl_pack is not None:
            sp = Path(ssl_pack)
            t_specs = [(n, sp / f"{n}_ct96.npy", sp / f"{n}_valid96.npy") for n, _, _ in TARGET_CANVASES]
            o_specs = [(n, sp / f"{n}_ct96.npy", sp / f"{n}_valid96.npy") for n, _, _ in OTHER_CANVASES]
            self.target_canvases = [x for x in (_load_canvas_entry(*c) for c in t_specs) if x is not None]
            self.other_canvases = [x for x in (_load_canvas_entry(*c) for c in o_specs) if x is not None]
            self.studio_by_scroll = {}
            f841 = sp / "studio_PHerc0841.npy"
            if f841.exists():
                arr841 = np.load(f841, mmap_mode="r")
                self.studio_by_scroll["PHerc0841"] = [arr841[i] for i in range(len(arr841))]
                print(f"  SSL studio PHerc0841          : {len(arr841):,} unlabeled 512x512x16 tiles (pack)", flush=True)
            if donor_pack is not None:
                dp = Path(donor_pack)
                cts = np.load(dp / "cts.npy", mmap_mode="r")
                meta = json.loads((dp / "meta.json").read_text())
                for sc in ("PHerc0814", "PHerc0009B"):
                    idxs = [i for i, m in enumerate(meta) if m["scroll"] == sc][:max_studio_per_scroll]
                    if idxs:
                        self.studio_by_scroll[sc] = [cts[i] for i in idxs]
                        print(f"  SSL studio {sc:18s}: {len(idxs):,} unlabeled 512x512x16 tiles (donor_pack)", flush=True)
        else:
            self.target_canvases = [x for x in (_load_canvas_entry(*c) for c in TARGET_CANVASES) if x is not None]
            self.other_canvases = [x for x in (_load_canvas_entry(*c) for c in OTHER_CANVASES) if x is not None]

            rng = np.random.default_rng(88888)
            self.studio_by_scroll = {}
            for scroll in ("PHerc0814", "PHerc0009B", "PHerc0841"):
                tiles_out = []
                ds_list = []
                for d in sorted(STUDIO.iterdir()):
                    if not (d / "ct-tiles.npy").exists() or not (d / "render.json").exists():
                        continue
                    sel = json.loads((d / "selection.json").read_text()) if (d / "selection.json").exists() else {}
                    ren = json.loads((d / "render.json").read_text())
                    rec = ren.get("recipe", {})
                    sc = sel.get("scroll") or (rec["url"].split("amazonaws.com/")[1].split("/")[0] if "url" in rec else "")
                    if sc == scroll:
                        ds_list.append(d)
                rng.shuffle(ds_list)
                for d in ds_list:
                    if len(tiles_out) >= max_studio_per_scroll:
                        break
                    ct = np.load(d / "ct-tiles.npy", mmap_mode="r")
                    take = min(max(8, max_studio_per_scroll // max(1, len(ds_list) // 2)), len(ct), max_studio_per_scroll - len(tiles_out))
                    for p in rng.choice(len(ct), size=take, replace=False):
                        tile = np.asarray(ct[p], dtype=np.uint8)
                        if (tile > 5).mean() < 0.35:
                            continue
                        tiles_out.append(np.ascontiguousarray(tile.transpose(2, 0, 1)))
                if tiles_out:
                    self.studio_by_scroll[scroll] = tiles_out
                    print(f"  SSL studio {scroll:18s}: {len(tiles_out):,} unlabeled 512x512x16 tiles", flush=True)

        self.target_sources = [("tcanvas", i) for i in range(len(self.target_canvases))]
        if "PHerc0841" in self.studio_by_scroll:
            self.target_sources.extend([("studio", "PHerc0841"), ("studio", "PHerc0841")])
        self.other_sources = [("ocanvas", i) for i in range(len(self.other_canvases))]
        for sc in ("PHerc0814", "PHerc0009B"):
            if sc in self.studio_by_scroll:
                self.other_sources.append(("studio", sc))
        print(
            f"  Transductive SSL bank ready: {len(self.target_sources)} target ({self.target_frac:.0%}) "
            f"+ {len(self.other_sources)} other ({1-self.target_frac:.0%})",
            flush=True,
        )


def load_donor_splits(donor_pack: str | None = None):
    if donor_pack:
        dp = Path(donor_pack)
        cts = np.load(dp / "cts.npy", mmap_mode="r")
        msks = np.load(dp / "masks.npy", mmap_mode="r")
        meta = json.loads((dp / "meta.json").read_text())
        items = [{"ct": cts[i], "mask": msks[i], "scroll": m["scroll"], "is_bare": bool(m["is_bare"])} for i, m in enumerate(meta)]
        print(f"Loaded mmap donor pack {dp}: {len(items)} tiles", flush=True)
    else:
        from resunet_384_wholeletter import load_all_donor_tiles_with_bare
        items = load_all_donor_tiles_with_bare(TRAIN_SCROLLS)
    rng_sp = np.random.default_rng(42)
    idx = np.arange(len(items))
    rng_sp.shuffle(idx)
    nv = max(1, int(round(len(items) * 0.10)))
    va = [items[i] for i in idx[:nv]]
    tr = [items[i] for i in idx[nv:]]
    return tr, va


def run_fast_ssl(
    arch: str,
    out_dir: Path,
    steps: int = 6000,
    batch_size: int = 32,
    micro_batch: int = 32,
    lr: float = 3e-4,
    depth_jitter: int = 3,
    n_loops: int = 6,
    mad_mode: str = "exact_384",
    use_triton: bool = True,
    compile_model: bool = True,
    ssl_pack: str | None = None,
    donor_pack: str | None = None,
    seed: int = 0,
    device: str = "cuda",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / f"ssl_{arch}_s{seed}_{steps}.pt"
    if final_ckpt.exists():
        print(f"Reusing existing SSL checkpoint: {final_ckpt}", flush=True)
        return final_ckpt

    configure_cuda_fast_defaults()
    _init_seed(seed)
    bank = TransductiveSSLBank128Fast(max_studio_per_scroll=1000, target_frac=0.50, ssl_pack=ssl_pack, donor_pack=donor_pack)
    sampler = FastSSLBankSampler(bank)

    seg_tmp, dec16, arch_cls, arch_kw = build_arch(arch, n_loops=n_loops)
    ssl_mod = EMAMomentumSSL(
        student_enc=seg_tmp.encoder,
        decoder=dec16,
        dim=320,
        hid=320,
        out_dim=256,
        use_bn=True,
        inv_weight=0.25,
        zpol_weight=0.10,
        var_weight=0.04,
        base_momentum=0.996,
    ).to(device)
    del seg_tmp

    n_params = sum(p.numel() for p in ssl_mod.online_parameters())
    params = ssl_mod.online_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.10, final_div_factor=20.0)
    accum = max(1, batch_size // micro_batch)
    assert batch_size == micro_batch * accum

    ssl_fwd = torch.compile(ssl_mod, mode="default") if compile_model else ssl_mod
    print(
        f"\n=== Fast 10-Scroll Transductive EMA-SSL [arch={arch} ({arch_cls}, {n_params/1e6:.2f}M online) | "
        f"steps={steps} | batch={batch_size} ({micro_batch}x{accum}) | dj=+-{depth_jitter} | "
        f"mad={mad_mode} triton={use_triton} compile={compile_model}] ===",
        flush=True,
    )

    specs = [((micro_batch, 16, 128, 128), torch.uint8), ((micro_batch,), torch.bool)]
    def fill_fn(bufs, rng):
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

    with PinnedBatchPrefetcher(specs, fill_fn, device=device, seed=seed + 31000, num_slots=3) as pf:
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                td0 = time.monotonic()
                raw_u8, is_st = pf.next_batch()
                t_data_acc += time.monotonic() - td0

                loss, l_rec, l_inv, l_z = ssl_fwd(
                    raw_u8,
                    is_st,
                    depth_jitter=depth_jitter,
                    apply_d4=True,
                    mask_ratio_student=0.45,
                    mask_ratio_teacher=0.0,
                    mad_mode=mad_mode,
                    use_triton=use_triton,
                    use_bf16=True,
                )
                (loss / accum).backward()
                rec_acc += l_rec / accum
                inv_acc += l_inv / accum
                z_acc += l_z / accum

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ssl_mod.update_teacher(step=step, total_steps=steps)
            n_log += 1

            if step % 250 == 0 or step == steps:
                torch.cuda.synchronize()
                now = time.monotonic()
                win_s = now - t_win
                step_ms = 1000.0 * win_s / max(1, n_log)
                data_ms = 1000.0 * t_data_acc / max(1, n_log)
                cps = batch_size / max(1e-6, step_ms / 1000.0)
                eta_m = ((steps - step) * (step_ms / 1000.0)) / 60.0
                vram = torch.cuda.max_memory_allocated() / 1e6
                rv = (rec_acc / n_log).item()
                iv = (inv_acc / n_log).item()
                zv = (z_acc / n_log).item()
                print(
                    f"  [FastSSL {arch:11s} s{seed}] step={step:5d}/{steps} rec={rv:.4f} inv={iv:.4f} zpol={zv:.4f} "
                    f"| data={data_ms:.1f}ms step={step_ms:.0f}ms ({cps:.1f} crops/s, VRAM={vram:.0f}MB) ETA={eta_m:.1f}m",
                    flush=True,
                )
                logs.append({"step": step, "rec": rv, "inv": iv, "zpol": zv, "data_ms": data_ms, "step_ms": step_ms, "crops_s": cps})
                t_win = now
                t_data_acc = 0.0
                n_log = 0
                rec_acc.zero_(); inv_acc.zero_(); z_acc.zero_()

            if step in (3000, steps):
                ck = out_dir / f"ssl_{arch}_s{seed}_{step}.pt"
                torch.save(
                    {
                        "enc": ssl_mod.student_enc.state_dict(),
                        "teacher_enc": ssl_mod.teacher_enc.state_dict(),
                        "arch": arch,
                        "arch_cls": arch_cls,
                        "arch_kwargs": arch_kw,
                        "mad_mode": mad_mode,
                        "step": step,
                        "seed": seed,
                    },
                    ck,
                )
                print(f"  Saved fast SSL checkpoint: {ck}", flush=True)

    _write_json(out_dir / f"ssl_{arch}_log_s{seed}_{steps}.json", {"arch": arch, "steps": steps, "elapsed_s": time.monotonic() - t0, "logs": logs})
    return final_ckpt


def run_fast_sft(
    arch: str,
    tag: str,
    out_dir: Path,
    donor_tr,
    donor_va,
    enc_ckpt: str | None = None,
    use_teacher_enc: bool = False,
    steps: int = 8000,
    batch_size: int = 32,
    micro_batch: int = 32,
    lr: float = 4e-4,
    enc_lr_mult: float = 0.4,
    depth_jitter: int = 3,
    n_loops: int = 6,
    mad_mode: str = "exact_384",
    use_triton: bool = True,
    compile_model: bool = True,
    seed: int = 0,
    device: str = "cuda",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{tag}_s{seed}_ema.pt"
    if ckpt_path.exists():
        print(f"Reusing existing SFT EMA checkpoint: {ckpt_path}", flush=True)
        return ckpt_path

    configure_cuda_fast_defaults()
    _init_seed(seed + 100)
    model, _, arch_cls, arch_kw = build_arch(arch, n_loops=n_loops)
    model = model.to(device)

    if enc_ckpt is not None:
        sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
        if isinstance(sd, dict):
            key = "teacher_enc" if (use_teacher_enc and "teacher_enc" in sd) else ("enc" if "enc" in sd else None)
            enc_sd = sd[key] if key else sd
        else:
            enc_sd = sd
        missing, unexpected = model.encoder.load_state_dict(enc_sd, strict=False)
        print(f"  Loaded encoder from {enc_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    if enc_ckpt is not None:
        pg = [
            {"params": list(model.encoder.parameters()), "lr": lr * enc_lr_mult},
            {"params": list(model.decoder.parameters()), "lr": lr},
        ]
        max_lrs = [lr * enc_lr_mult, lr]
    else:
        pg = [{"params": list(model.parameters()), "lr": lr}]
        max_lrs = [lr]

    opt = torch.optim.AdamW(pg, weight_decay=0.02, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=steps, pct_start=0.10, final_div_factor=30.0)
    accum = max(1, batch_size // micro_batch)
    assert batch_size == micro_batch * accum

    model_fwd = torch.compile(model, mode="default") if compile_model else model
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n=== Fast SFT [{tag} | arch={arch} ({arch_cls}, {n_params/1e6:.2f}M) | seed={seed} | "
        f"steps={steps} | batch={batch_size} ({micro_batch}x{accum}) | dj=+-{depth_jitter} | "
        f"mad={mad_mode} triton={use_triton} compile={compile_model}] ===",
        flush=True,
    )

    tr_idx = FastDonorIndex(donor_tr)
    va_idx = FastDonorIndex(donor_va)
    specs = [((micro_batch, 16, 192, 192), torch.uint8), ((micro_batch, 192, 192), torch.uint8)]
    def fill_fn(bufs, rng):
        tr_idx.fill_batch_into(bufs[0], bufs[1], rng, augment=True, bare_frac=0.25)

    # Prebuild deterministic validation batches once on CPU for fast zero-noise val tracking
    vrng = np.random.default_rng(999)
    val_batches = []
    vb = min(16, micro_batch)
    for _ in range(8):
        r192 = np.empty((vb, 16, 192, 192), dtype=np.uint8)
        l192 = np.empty((vb, 192, 192), dtype=np.uint8)
        va_idx.fill_batch_into(r192, l192, vrng, augment=False, bare_frac=0.0)
        val_batches.append((torch.from_numpy(r192), torch.from_numpy(l192)))

    t0 = time.monotonic()
    t_win = t0
    t_data_acc = 0.0
    n_log = 0
    sup_acc = torch.zeros((), device=device)
    logs = []
    all_params = list(model.parameters())

    with PinnedBatchPrefetcher(specs, fill_fn, device=device, seed=seed + 42000, num_slots=3) as pf:
        for step in range(1, steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                td0 = time.monotonic()
                r192_u8, l192_u8 = pf.next_batch()
                t_data_acc += time.monotonic() - td0

                xb, yb = augment_sft_batch_fast(
                    r192_u8, l192_u8, augment=True, depth_jitter=depth_jitter,
                    mad_mode=mad_mode, use_triton=use_triton,
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model_fwd(xb)
                loss = central96_hardneg_bce_dice_fast(lg.float(), yb)
                (loss / accum).backward()
                sup_acc += loss.detach() / accum

            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()
            dec_ema = 0.996 if step > 400 else 0.98
            foreach_ema_update(ema, model, decay=dec_ema, copy_buffers=True)
            n_log += 1

            if step % 500 == 0 or step == steps:
                ema.eval()
                vls = []
                with torch.inference_mode():
                    for vr, vl in val_batches:
                        xv, yv = augment_sft_batch_fast(
                            vr.to(device, non_blocking=True), vl.to(device, non_blocking=True),
                            augment=False, depth_jitter=0, mad_mode=mad_mode, use_triton=use_triton,
                        )
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            vls.append(float(central96_hardneg_bce_dice_fast(ema(xv).float(), yv)))
                torch.cuda.synchronize()
                now = time.monotonic()
                win_s = now - t_win
                step_ms = 1000.0 * win_s / max(1, n_log)
                data_ms = 1000.0 * t_data_acc / max(1, n_log)
                cps = batch_size / max(1e-6, step_ms / 1000.0)
                eta_m = ((steps - step) * (step_ms / 1000.0)) / 60.0
                vram = torch.cuda.max_memory_allocated() / 1e6
                sv = (sup_acc / n_log).item()
                val_l = float(np.mean(vls))
                print(
                    f"  [FastSFT {tag:18s} s{seed}] step={step:5d}/{steps} sup={sv:.3f} ema_val={val_l:.3f} "
                    f"| data={data_ms:.1f}ms step={step_ms:.0f}ms ({cps:.1f} crops/s, VRAM={vram:.0f}MB) ETA={eta_m:.1f}m",
                    flush=True,
                )
                logs.append({"step": step, "sup": sv, "ema_val": val_l, "data_ms": data_ms, "step_ms": step_ms, "crops_s": cps})
                t_win = now
                t_data_acc = 0.0
                n_log = 0
                sup_acc.zero_()

            if step == 5000 and steps > 5000:
                torch.save(
                    {"state_dict": ema.state_dict(), "arch": arch_cls, "arch_kwargs": arch_kw, "norm_mode": "resunet384" if "384" in mad_mode else "transductive"},
                    out_dir / f"{tag}_s{seed}_step5000_ema.pt",
                )

    torch.save(
        {"state_dict": ema.state_dict(), "arch": arch_cls, "arch_kwargs": arch_kw, "norm_mode": "resunet384" if "384" in mad_mode else "transductive"},
        ckpt_path,
    )
    _write_json(out_dir / f"{tag}_s{seed}_log.json", {"tag": tag, "arch": arch, "arch_cls": arch_cls, "seed": seed, "steps": steps, "elapsed_s": time.monotonic() - t0, "logs": logs})
    return ckpt_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ssl", "sft", "full"])
    ap.add_argument("--arch", required=True, choices=["base", "deep", "looped", "looped_fast"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--ssl-steps", type=int, default=6000)
    ap.add_argument("--sft-steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--ssl-lr", type=float, default=3e-4)
    ap.add_argument("--enc-lr-mult", type=float, default=0.4)
    ap.add_argument("--depth-jitter", type=int, default=3)
    ap.add_argument("--n-loops", type=int, default=6)
    ap.add_argument("--mad-mode", default="exact_384", choices=["exact_384", "strided_384", "strided_h1", "winsor_zscore"])
    ap.add_argument("--no-triton", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--enc-ckpt", default=None)
    ap.add_argument("--use-teacher-enc", action="store_true")
    ap.add_argument("--donor-pack", default=None)
    ap.add_argument("--ssl-pack", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-after", action="store_true")
    ap.add_argument("--mask-only-eval", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    use_triton = not args.no_triton
    compile_m = not args.no_compile

    if args.mode == "ssl":
        run_fast_ssl(
            args.arch, out_dir, steps=args.ssl_steps, batch_size=args.batch, micro_batch=args.micro_batch,
            lr=args.ssl_lr, depth_jitter=args.depth_jitter, n_loops=args.n_loops,
            mad_mode=args.mad_mode, use_triton=use_triton, compile_model=compile_m,
            ssl_pack=args.ssl_pack, donor_pack=args.donor_pack, seed=args.seed,
        )
    elif args.mode == "sft":
        tr, va = load_donor_splits(args.donor_pack)
        tag = args.tag or f"{args.arch}_{'ssl' if args.enc_ckpt else 'scratch'}"
        ck = run_fast_sft(
            args.arch, tag, out_dir, tr, va, enc_ckpt=args.enc_ckpt, use_teacher_enc=args.use_teacher_enc,
            steps=args.sft_steps, batch_size=args.batch, micro_batch=args.micro_batch, lr=args.lr,
            enc_lr_mult=args.enc_lr_mult, depth_jitter=args.depth_jitter, n_loops=args.n_loops,
            mad_mode=args.mad_mode, use_triton=use_triton, compile_model=compile_m, seed=args.seed,
        )
        if args.eval_after and not args.donor_pack:
            from fast_locked_eval import evaluate_ckpt_locked_fast
            evaluate_ckpt_locked_fast(
                ck, f"{tag}_s{args.seed}", out_dir,
                norm_mode="resunet384" if "384" in args.mad_mode else "transductive",
                mask_only=args.mask_only_eval, compile_model=compile_m,
            )
    elif args.mode == "full":
        enc_ck = run_fast_ssl(
            args.arch, out_dir, steps=args.ssl_steps, batch_size=args.batch, micro_batch=args.micro_batch,
            lr=args.ssl_lr, depth_jitter=args.depth_jitter, n_loops=args.n_loops,
            mad_mode=args.mad_mode, use_triton=use_triton, compile_model=compile_m,
            ssl_pack=args.ssl_pack, donor_pack=args.donor_pack, seed=args.seed,
        )
        tr, va = load_donor_splits(args.donor_pack)
        tag = args.tag or f"{args.arch}_trans_ssl{args.ssl_steps//1000}k"
        ck = run_fast_sft(
            args.arch, tag, out_dir, tr, va, enc_ckpt=str(enc_ck), use_teacher_enc=args.use_teacher_enc,
            steps=args.sft_steps, batch_size=args.batch, micro_batch=args.micro_batch, lr=args.lr,
            enc_lr_mult=args.enc_lr_mult, depth_jitter=args.depth_jitter, n_loops=args.n_loops,
            mad_mode=args.mad_mode, use_triton=use_triton, compile_model=compile_m, seed=args.seed,
        )
        if args.eval_after and not args.donor_pack:
            from fast_locked_eval import evaluate_ckpt_locked_fast
            evaluate_ckpt_locked_fast(
                ck, f"{tag}_s{args.seed}", out_dir,
                norm_mode="resunet384" if "384" in args.mad_mode else "transductive",
                mask_only=args.mask_only_eval, compile_model=compile_m,
            )


if __name__ == "__main__":
    main()
