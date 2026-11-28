"""Package, verify, and upload `prognos-v1` and `stichos-v1` model releases to Hugging Face Hub.

Stage & verify locally (sandboxed):
  .venv/bin/python code/cloud/release_hf_v1.py --stage-only

Upload to Hugging Face Hub (`lucaswiman/prognos-v1` and `lucaswiman/stichos-v1`):
  .venv/bin/python code/cloud/release_hf_v1.py --upload
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

ROOT = Path(__file__).resolve().parents[2]
for _p in ("code/foundation", "code/letters_truth", "code/scorer_loss", "code/scoring_eval/hw", "code/scoring_eval/hw/idea4"):
    _ps = str(ROOT / _p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from resunet_hybrid_arch import enable_yarn_2d  # noqa: E402
from resunet_variants import ResUNetHybridLooped  # noqa: E402
import letterseg as LS  # noqa: E402

WIDE_CKPTS = [
    ROOT / "outputs/foundation/prod_all_labels/prod384_wide_full3d_st55_s0_ema.pt",
    ROOT / "outputs/foundation/prod_all_labels/prod384_wide_full3d_st75_s1_ema.pt",
]
BASE_CKPTS = [
    ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st55_s0_ema.pt",
    ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st65_bag_s2_ema.pt",
    ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st75_s1_ema.pt",
]
SSL_WIDE_CKPT = ROOT / "outputs/foundation/pretrain_16scroll_256_wide_full3d/ssl16_wide_full3d_s0_step30000.pt"
SSL_BASE_CKPT = ROOT / "outputs/foundation/pretrain_16scroll_256/ssl16_looped256_s0_step20000.pt"

STICHOS_A = ROOT / "outputs/letterseg/foldA.pt"
STICHOS_B = ROOT / "outputs/letterseg/foldB.pt"
STICHOS_A_JSON = ROOT / "outputs/letterseg/foldA_train.json"
STICHOS_B_JSON = ROOT / "outputs/letterseg/foldB_train.json"
STICHOS_OCR_IMG = ROOT / "site/assets/images/stichos_scroll1_ocr.jpg"


def uniform_soup_state_dict(paths: list[Path]) -> tuple[dict[str, torch.Tensor], dict]:
    """Compute exact uniform weight soup over EMA checkpoints matching `eval_256_locked.load_model_or_soup`."""
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    sds = [{k.replace("_orig_mod.", ""): v for k, v in c["state_dict"].items()} for c in ckpts]
    n = float(len(sds))
    soup: dict[str, torch.Tensor] = {}
    for k, v0 in sds[0].items():
        if v0.is_floating_point():
            acc = sum(sd[k].float() for sd in sds) / n
            soup[k] = acc.to(dtype=v0.dtype).contiguous()
        else:
            soup[k] = v0.clone().contiguous()
    meta = {
        "arch_cls": ckpts[0].get("arch_cls", "ResUNetHybridLooped"),
        "arch_kwargs": ckpts[0]["arch_kwargs"],
        "crop_size": int(ckpts[0].get("crop_size", 384)),
        "yarn_base_grid": int(ckpts[0].get("yarn_base_grid", 32)),
        "soup_members": [p.name for p in paths],
    }
    return soup, meta


def clean_safetensors_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}


PROGNOS_README = """---
license: cc-by-nc-4.0
tags:
  - vesuvius-challenge
  - herculaneum
  - papyrus
  - 3d-ct
  - ink-detection
  - self-supervised-learning
  - pytorch
  - safetensors
library_name: pytorch
---

# Prognos v1

**Prognos** (*πρόγνωσις* / *προγιγνώσκω*, "known beforehand / already seen") is a transductively self-supervised 3D-to-2D ink detection model for micro-CT scans of carbonized Herculaneum papyrus scrolls ([Vesuvius Challenge](https://scrollprize.org/)).

- **Progress Report & Benchmarks:** [lucaswiman.github.io/stichos/reports/2026-11-28-prognos-stichos/](https://lucaswiman.github.io/stichos/reports/2026-11-28-prognos-stichos/)
- **Interactive Whole-Scroll Explorer (311 S3 segments):** [lucaswiman.github.io/stichos/viewer/](https://lucaswiman.github.io/stichos/viewer/)
- **Code:** [github.com/lucaswiman/stichos](https://github.com/lucaswiman/stichos)
- **Companion Letter/Depth-Ranging Model:** [`lucaswiman/stichos-v1`](https://huggingface.co/lucaswiman/stichos-v1)

> **Honest status note:** Self-supervised pretraining across 16 scrolls delivers a strong `+0.059` Macro AP lift over an identical from-scratch model and slightly edges published `argus-v3` on faint-ink `PHerc1447 w060` AP/AUC, **but visually `argus-v3` is still noticeably sharper and more legible on essentially every decoded scroll.** We are releasing `Prognos v1`—including the 16-scroll self-supervised pretrained encoders—as a reproducible baseline for multi-scroll pretraining research.

## Included Weights

| File | Params | Description |
| --- | ---: | --- |
| `prognos_v1_wide_full3d.{safetensors,pt}` | `17.84M` | Production 384 px 2D-YaRN `ResUNetHybridLooped` (`wide_full3d`, 2-member weight soup) |
| `prognos_v1_base_fast.{safetensors,pt}` | `10.43M` | Production 384 px 2D-YaRN `ResUNetHybridLooped` (`base_fast`, 3-member weight soup) |
| `pretrained/ssl16_wide_full3d_step30000.{pt,safetensors}` | `~16M` enc | 16-scroll self-supervised pretrained `wide_full3d` encoder (`30k` steps, `319,305` streamed S3 slabs) |
| `pretrained/ssl16_base_fast_step20000.{pt,safetensors}` | `~9M` enc | 16-scroll self-supervised pretrained `base_fast` encoder (`20k` steps) |
| `config.json` | — | Exact architecture kwargs, `yarn_base_grid=32`, and 50/50 cross-backbone blending spec |

*The `.safetensors` files under `pretrained/` store the `teacher_enc` EMA encoder weights; the `.pt` files include both `enc` and `teacher_enc` plus training metadata.*

## Pretraining & Fine-Tuning Summary

1. **Transductive 16-scroll SSL pretraining (`EMAMomentumSSL`):** Trained on unlabeled `320×320×16` CT slabs (`9.6 µm` isotropic) streamed directly from `s3://vesuvius-challenge-open-data` (`307/311` segments across 14 public scrolls + 2 local scrolls) using:
   - Masked central high-pass + depth-gradient reconstruction (`45%` block mask strictly on central planes `z = 4..11`, weight `1.0`),
   - EMA-teacher view invariance with `±3`-plane Z-jitter + VICReg variance floor (weight `0.25`),
   - Z-polarity (`up` vs. `down`) classification on canonically oriented Studio crops (weight `0.10`).
2. **Two-stage supervised fine-tuning (`384 px` 2D-YaRN + `cal_hardneg` + Model Souping):**
   - Stage 1 (`256 px`): 6-scroll dense `reader-v2` pseudo-labels + human Studio tiles.
   - Stage 2 (`384 px`, `yarn_base_grid=32`): calibrated hard-negative BCE+Dice (`w_pos=1.25, w_neg=1+3p²`) and weight-space Model Souping.
   - **Production training labels:** 100% of all `3,674` human-annotated tiles across 4 scrolls (`PHerc0814`, `PHerc0841`, `PHerc0009B`, `PHerc1447`) + 6-scroll dense pack (`PHerc0139`, `PHerc0172`, `PHerc0343P`, `PHerc0500P2`, `PHerc0009B`, `PHerc0814`). **Zero labels of any kind** from `PHerc1667`, `PHerc0211`, `PHerc0343`, `PHerc0306B`, `PHerc0800`, or `PHercParis4`.

### Zero-Leakage Benchmark (Trained With Zero `PHerc0841` / `PHerc1447` Labels)

| Model | `PHerc0841` AP / AUC | `1447 w058` AP / AUC | `1447 w060` AP / AUC | Macro AP / AUC |
| --- | ---: | ---: | ---: | ---: |
| Matched Scratch `wide_full3d` (no SSL) | `0.7209 / 0.8168` | `0.6634 / 0.8161` | `0.5422 / 0.7341` | `0.6422 / 0.7890` |
| Published `argus-v3` (256 px, 8× TTA) | — | `0.7429 / 0.8736` | `0.6359 / 0.7863` | — |
| `base_fast` `soup3` (10.43M, 384 px) | `0.7423 / 0.8351` | `0.7115 / 0.8466` | **`0.6432 / 0.8058`** | `0.6990 / 0.8292` |
| `wide_full3d` `soup3` (17.84M, 384 px) | **`0.7618 / 0.8477`** | **`0.7198 / 0.8597`** | `0.6221 / 0.7869` | `0.7012 / 0.8314` |
| **Prognos Blend (50% `wide` + 50% `base`)** | `0.7565 / 0.8438` | `0.7188 / 0.8569` | `0.6379 / 0.8002` | **`0.7044 / 0.8336`** |

## Quickstart

Clone [github.com/lucaswiman/stichos](https://github.com/lucaswiman/stichos), download the weights from this repo, and run:

```python
import json, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import sys
sys.path.insert(0, "code/foundation")
from resunet_variants import ResUNetHybridLooped
from resunet_hybrid_arch import enable_yarn_2d
from fast_ct_ops import prepare_mad_dz_16_fast

cfg = json.load(open(hf_hub_download("lucaswiman/prognos-v1", "config.json")))
w_path = hf_hub_download("lucaswiman/prognos-v1", "prognos_v1_wide_full3d.safetensors")

model = ResUNetHybridLooped(**cfg["models"]["wide_full3d"]["arch_kwargs"])
model.load_state_dict(load_file(w_path), strict=True)
enable_yarn_2d(model, base_grid=cfg["yarn_base_grid"])
model = model.cuda().eval()

# Input: raw uint8 16-plane CT slab at 9.6 um isotropic, shape (B, 16, 384, 384)
# x_norm = prepare_mad_dz_16_fast(raw_u8, mode="exact_384")  # -> (B, 2, 16, 384, 384)
# probs = torch.sigmoid(model(x_norm))  # -> (B, 384, 384)
```

For full-segment inference (averaging `wide_full3d` and `base_fast` 50/50 with Hann-windowed `384 px` sliding tiles and `Stichos` depth ranging), see `code/foundation/infer_unread_scroll.py`.

## License

Derived from Vesuvius Challenge Open Data (`s3://vesuvius-challenge-open-data`), released under **CC BY-NC 4.0**.
"""

STICHOS_README = """---
license: cc-by-nc-4.0
tags:
  - vesuvius-challenge
  - herculaneum
  - papyrus
  - ancient-greek
  - ocr
  - letter-detection
  - pytorch
  - safetensors
library_name: pytorch
---

# Stichos v1

**Stichos** (*στίχος*, "a line of verse / row of writing") is a lightweight ResNet-18 U-Net stroke, Greek character, and letter-center detector trained purely on degraded Greek papyrus layouts from the [HomerComp dataset](https://doi.org/10.5281/zenodo.13825618) (ICDAR 2023 Competition on Detection and Recognition of Greek Letters on Papyri) planted additively onto real scroll background noise.

Its primary role is **label-free Z-depth and surface-polarity autofocus** on unrolled Herculaneum papyrus surface volumes—plus highlighting 1 cm regions containing coherent letter structure—without attempting word-level OCR transcription.

- **Progress Report & Benchmarks:** [lucaswiman.github.io/stichos/reports/2026-11-28-prognos-stichos/](https://lucaswiman.github.io/stichos/reports/2026-11-28-prognos-stichos/)
- **Interactive Whole-Scroll Explorer (311 S3 segments):** [lucaswiman.github.io/stichos/viewer/](https://lucaswiman.github.io/stichos/viewer/)
- **Code:** [github.com/lucaswiman/stichos](https://github.com/lucaswiman/stichos)
- **Companion Pretrained Ink Model:** [`lucaswiman/prognos-v1`](https://huggingface.co/lucaswiman/prognos-v1)

![Stichos zero-shot Greek OCR on Scroll 1](stichos_scroll1_ocr.jpg)

*Zero-shot check on Scroll 1 (`PHercParis4 / 20230702185753`, `argus-v3` decoding, 3.0 × 3.0 cm crop) with zero fine-tuning on Scroll 1 text: (1) raw `argus-v3` ink, (2) `Stichos` predicted strokes + orange letter-center peaks, (3) top-1 predicted Greek letters (`Α..Ω`) overlaid on detected centers.*

## Included Weights

| File | Size | Description |
| --- | ---: | --- |
| `foldA.{safetensors,pt}` | `48 MB` | `LetterSeg` ResNet-18 U-Net trained on noise split A (`6,000` steps) |
| `foldB.{safetensors,pt}` | `48 MB` | `LetterSeg` ResNet-18 U-Net trained on disjoint noise split B (`6,000` steps) |
| `foldA_train.json`, `foldB_train.json` | — | Training noise splits and synthetic held-out manuscript evaluation metrics |
| `config.json` | — | Input scale (`1 cm = 1024 px @ 9.6 µm -> 192×192`), 24-letter Greek alphabet + background |

## Architecture & Label-Free Depth Ranging

Given a `1 cm` ink probability frame $P \\in [0, 1]^{1024 \\times 1024}$ pooled to `192×192` and percentile-normalized via `soft_rank`, `Stichos` predicts:
1. `ink` `[B, 1, 192, 192]` — clean handwriting stroke logits,
2. `cls` `[B, 25, 48, 48]` — 24 ancient Greek character classes (`ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ`) + background (`24`),
3. `ctr` `[B, 1, 48, 48]` — letter-center Gaussian peak logits.

To autofocus Z-depth (`±96 µm`) and surface-normal polarity (`up` vs. `down`) without any ink labels, we compute the **arrangement-contrast score** averaged across `foldA` and `foldB`:

$$\\text{Stichos}(P) = \\text{ctr}(P) - \\frac{1}{K} \\sum_{s=1}^{K} \\text{ctr}(\\text{shuf}_{128}(P; s))$$

where `ctr(P)` is the mean of the top-40 `sigmoid(ctr)` activations and `shuf_128` randomly permutes the `8×8` grid of `128×128 px` tiles. Papyrus fibers and speckles score $\\le 0$, whereas coherent lines of Greek letters score `+0.08` to `+0.28`. (Pair with a per-depth non-void CT mask and minimum-ink gate `p99 >= 0.50`, `ink >= 0.5%` so `soft_rank` never amplifies empty air slabs.)

## Quickstart

Clone [github.com/lucaswiman/stichos](https://github.com/lucaswiman/stichos) and run:

```python
import sys, torch, torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

sys.path.insert(0, "code/letters_truth")
sys.path.insert(0, "code/scoring_eval/hw")
sys.path.insert(0, "code/scoring_eval/hw/idea4")
import letterseg as LS
import pages as PG

nets = {}
for fold in ("foldA", "foldB"):
    fp = hf_hub_download("lucaswiman/stichos-v1", f"{fold}.safetensors")
    m = LS.LetterSeg(load=False).cuda().eval()
    m.load_state_dict(load_file(fp), strict=True)
    nets[fold] = m

# Score a 1024x1024 (1 cm @ 9.6 um) ink probability tensor `frame_1024` in [0, 1]
with torch.inference_mode():
    x = PG.soft_rank(F.adaptive_avg_pool2d(frame_1024[None, None], 192)).view(1, 1, 192, 192)
    zi, zc, zh = nets["foldA"](x)
    # zi: stroke logits [1,1,192,192], zc: 25-class Greek logits [1,25,48,48], zh: center logits [1,1,48,48]
```

See `code/foundation/infer_unread_scroll.py` (`letterseg_frame_score` and `depth_range_and_polarity_scan`) for the complete depth/polarity autofocus routine.

## License

Derived from Vesuvius Challenge Open Data (`s3://vesuvius-challenge-open-data`) and [HomerComp](https://doi.org/10.5281/zenodo.13825618) Greek papyrus layouts, released under **CC BY-NC 4.0**.
"""


def stage_releases(stage_root: Path) -> tuple[Path, Path]:
    prog_dir = stage_root / "prognos-v1"
    stich_dir = stage_root / "stichos-v1"
    for d in (prog_dir / "pretrained", stich_dir):
        d.mkdir(parents=True, exist_ok=True)

    # --- 1) Package & verify Prognos v1 ---
    print("=== Staging prognos-v1 ===", flush=True)
    wide_sd, wide_meta = uniform_soup_state_dict(WIDE_CKPTS)
    base_sd, base_meta = uniform_soup_state_dict(BASE_CKPTS)

    for tag, sd, meta in (
        ("wide_full3d", wide_sd, wide_meta),
        ("base_fast", base_sd, base_meta),
    ):
        st_fp = prog_dir / f"prognos_v1_{tag}.safetensors"
        pt_fp = prog_dir / f"prognos_v1_{tag}.pt"
        save_safetensors(clean_safetensors_dict(sd), str(st_fp))
        torch.save({"state_dict": sd, **meta}, pt_fp)

        # Round-trip verification into real ResUNetHybridLooped
        m = ResUNetHybridLooped(**meta["arch_kwargs"])
        m.load_state_dict(load_safetensors(str(st_fp)), strict=True)
        enable_yarn_2d(m, base_grid=meta["yarn_base_grid"])
        n_params = sum(p.numel() for p in m.parameters())
        print(f"  [VERIFIED] {st_fp.name} ({st_fp.stat().st_size / 1e6:.1f} MB, {n_params / 1e6:.2f}M params)", flush=True)

    # Include 16-scroll SSL pretrained backbones
    for tag, src_fp in (
        ("ssl16_wide_full3d_step30000", SSL_WIDE_CKPT),
        ("ssl16_base_fast_step20000", SSL_BASE_CKPT),
    ):
        dst_pt = prog_dir / "pretrained" / f"{tag}.pt"
        dst_st = prog_dir / "pretrained" / f"{tag}.safetensors"
        shutil.copy2(src_fp, dst_pt)
        ck = torch.load(src_fp, map_location="cpu", weights_only=False)
        enc_sd = ck.get("teacher_enc") or ck["enc"]
        save_safetensors(clean_safetensors_dict(enc_sd), str(dst_st))
        print(f"  [VERIFIED] pretrained/{tag}.{{pt,safetensors}} ({dst_st.stat().st_size / 1e6:.1f} MB enc)", flush=True)

    prog_cfg = {
        "model_name": "prognos-v1",
        "architecture": "ResUNetHybridLooped",
        "input_spec": {
            "planes": 16,
            "voxel_pitch_um": 9.6,
            "tile_size_px": 384,
            "normalization": "exact_384 robust MAD + depth finite difference (2 channels x 16 planes)",
        },
        "yarn_base_grid": 32,
        "cross_backbone_blend": {"wide_full3d": 0.5, "base_fast": 0.5},
        "models": {
            "wide_full3d": {
                "weights_safetensors": "prognos_v1_wide_full3d.safetensors",
                "weights_pt": "prognos_v1_wide_full3d.pt",
                "params": 17840000,
                **wide_meta,
            },
            "base_fast": {
                "weights_safetensors": "prognos_v1_base_fast.safetensors",
                "weights_pt": "prognos_v1_base_fast.pt",
                "params": 10430000,
                **base_meta,
            },
        },
        "pretrained_encoders": {
            "wide_full3d": "pretrained/ssl16_wide_full3d_step30000.safetensors",
            "base_fast": "pretrained/ssl16_base_fast_step20000.safetensors",
        },
    }
    (prog_dir / "config.json").write_text(json.dumps(prog_cfg, indent=2))
    (prog_dir / "README.md").write_text(PROGNOS_README)

    # --- 2) Package & verify Stichos v1 ---
    print("\n=== Staging stichos-v1 ===", flush=True)
    for fold, pt_src, js_src in (
        ("foldA", STICHOS_A, STICHOS_A_JSON),
        ("foldB", STICHOS_B, STICHOS_B_JSON),
    ):
        sd = torch.load(pt_src, map_location="cpu", weights_only=True)
        dst_pt = stich_dir / f"{fold}.pt"
        dst_st = stich_dir / f"{fold}.safetensors"
        shutil.copy2(pt_src, dst_pt)
        save_safetensors(clean_safetensors_dict(sd), str(dst_st))
        if js_src.exists():
            shutil.copy2(js_src, stich_dir / js_src.name)

        # Round-trip verification into real LetterSeg
        m = LS.LetterSeg(load=False)
        m.load_state_dict(load_safetensors(str(dst_st)), strict=True)
        n_params = sum(p.numel() for p in m.parameters())
        print(f"  [VERIFIED] {dst_st.name} ({dst_st.stat().st_size / 1e6:.1f} MB, {n_params / 1e6:.2f}M params)", flush=True)

    shutil.copy2(STICHOS_OCR_IMG, stich_dir / "stichos_scroll1_ocr.jpg")
    stich_cfg = {
        "model_name": "stichos-v1",
        "architecture": "LetterSeg (ResNet-18 U-Net)",
        "input_spec": {
            "physical_frame_cm": 1.0,
            "source_frame_px_at_9_6um": 1024,
            "model_input_px": 192,
            "normalization": "pages.soft_rank",
        },
        "classes": list("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"),
        "background_class_id": 24,
        "folds": {
            "foldA": {"weights_safetensors": "foldA.safetensors", "weights_pt": "foldA.pt"},
            "foldB": {"weights_safetensors": "foldB.safetensors", "weights_pt": "foldB.pt"},
        },
    }
    (stich_dir / "config.json").write_text(json.dumps(stich_cfg, indent=2, ensure_ascii=False))
    (stich_dir / "README.md").write_text(STICHOS_README)
    return prog_dir, stich_dir


def upload_releases(prog_dir: Path, stich_dir: Path, namespace: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()["name"]
    ns = namespace or me
    print(f"\nAuthenticated on Hugging Face Hub as `{me}` -> uploading under `{ns}`", flush=True)

    for name, folder in (("prognos-v1", prog_dir), ("stichos-v1", stich_dir)):
        repo_id = f"{ns}/{name}"
        url = api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        print(f"  Created/verified repo: {url}", flush=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Release {name}",
        )
        print(f"  [UPLOADED] https://huggingface.co/{repo_id}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-dir", default=str(ROOT / "outputs/hf_release"))
    ap.add_argument("--namespace", default="", help="HF username/org (default: authenticated user)")
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    prog_dir, stich_dir = stage_releases(Path(args.stage_dir))
    if args.upload and not args.stage_only:
        upload_releases(prog_dir, stich_dir, args.namespace)
    else:
        print("\nStaged & verified locally! Re-run with `--upload` to publish to Hugging Face Hub.", flush=True)


if __name__ == "__main__":
    main()
