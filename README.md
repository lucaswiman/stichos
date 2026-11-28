# Stichos

End-to-end 3D micro-CT ink detection, OCR-guided Z-depth focusing, and whole-scroll exploration for the [Vesuvius Challenge](https://scrollprize.org/) Herculaneum papyrus scrolls.

**[Browse the Research Report, Interactive Whole-Scroll Explorer, and Wrap-Ordered Scroll PDFs → https://lucaswiman.github.io/stichos/](https://lucaswiman.github.io/stichos/)**

## Overview

Decoding an unrolled Herculaneum surface volume straight from public S3 (`s3://vesuvius-challenge-open-data`) poses two linked problems: ink models trained on a few labeled scrolls struggle to generalize across different synchrotron beamlines and papyrus textures, and unrolled surface meshes often have inconsistent Z-depth offsets or inverted surface normals (putting the actual ink layer tens of microns off-center or upside-down).

This repository combines two models:

- **Prognos** (*πρόγνωσις* / *προγιγνώσκω*, "known beforehand / already seen") — a hybrid 3D-to-2D looped-RoPE U-Net (`ResUNetHybridLooped`, 17.8M + 10.4M cross-backbone model; weights on [Hugging Face: `lucaswiman/prognos-v1`](https://huggingface.co/lucaswiman/prognos-v1)) transductively self-supervised across 16 scrolls (319k fresh slabs streamed directly from public S3 at `$0` egress) and fine-tuned at `384 px` with 2D-YaRN. It improves `+0.059` Macro AP over a matched from-scratch baseline and slightly edges out published `argus-v3` on faint-ink `PHerc1447 w060` AP/AUC, though visually `argus-v3` is still noticeably cleaner and more legible across essentially every decoded scroll.
- **Stichos** (*στίχος*, "a line of verse / row of writing") — a ResNet-18 U-Net stroke and Greek letter-center detector (weights on [Hugging Face: `lucaswiman/stichos-v1`](https://huggingface.co/lucaswiman/stichos-v1)) trained on degraded [HomerComp](https://doi.org/10.5281/zenodo.13825618) Greek papyrus layouts planted additively onto real scroll background noise. Measuring how much its letter-center activations drop under 128 px tile shuffling gives a label-free arrangement-contrast score that automatically focuses Z-depth (`±96 µm`) and Z-normal polarity (`up` vs. `down`) and highlights 1 cm regions containing coherent letter structure—without attempting word-level OCR transcription.

## Results & Interactive Site

We ran the full `Stichos` depth-ranging + `argus-v3` + `Prognos` pipeline across all **311 publicly available surface volumes (14 scrolls)** on AWS Batch (plus 100% full uncropped local GB10 decoding for all 5 strictly zero-label scrolls). The GitHub Pages site at **[lucaswiman.github.io/stichos](https://lucaswiman.github.io/stichos/)** hosts:

- **[Progress Report (2026-11-28)](https://lucaswiman.github.io/stichos/reports/2026-11-28-prognos-stichos/):** Full writeup (authored by Gemini 4 Neon, directed by Lucas Wiman) covering `Stichos` and `Prognos` training, zero-shot Scroll 1 OCR accuracy, zero-leakage benchmarks, depth-ranging safeguards, per-scroll metrics, and black-and-white `argus-v3` vs. `Prognos` excerpts.
- **[Whole-Scroll Interactive Explorer](https://lucaswiman.github.io/stichos/viewer/):** Pinch/wheel zoom, drag pan, rotate 90°, flip live between `argus-v3` and `Prognos` (in Black Ink on White, Parchment, or Inferno), jump directly to `Stichos`-flagged 1 cm regions, and copy shareable coordinate URLs.
- **14 Wrap-Ordered Per-Scroll PDFs:** Clean full-page black-ink-on-white `argus-v3` folios ordered in physical wrap/spatial sequence (`w025 → w026 → ...`), with cover indexes pointing to the strongest `Stichos` text pages.

## Key Scripts

- `code/foundation/infer_unread_scroll.py` — End-to-end single-segment CLI (accepts local renders or live public S3 `--scroll-gid`, runs `Stichos` depth/polarity ranging + `argus-v3` and `Prognos`).
- `code/cloud/pretrain_16scroll_256_job.py` — Transductive 16-scroll self-supervised pretraining with async S3 ring-buffer streaming.
- `code/cloud/infer_all_s3_scrolls_job.py` & `code/cloud/submit_infer_all_s3.py` — Sharded, idempotent AWS Batch sweep across all 311 S3 segments.
- `code/letters_truth/letterseg.py` — `Stichos` (`LetterSeg`) synthetic-on-real-noise training and evaluation code.
- `code/viz/build_s3_decode_site.py` — Generates the static research report, whole-scroll WebP explorer, and 14 wrap-ordered B&W scroll PDFs into `site/`.

To preview the generated static site locally:

```bash
python3 -m http.server -d site 8766
```

## Data License Note

Raw CT volumes and derived ink overlays are based on the [Vesuvius Challenge Open Data](https://scrollprize.org/) (`s3://vesuvius-challenge-open-data`), distributed under **CC BY-NC**.
