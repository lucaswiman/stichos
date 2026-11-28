# Stichos — Session Handoff (`2026-11-28`)

Concise state summary for starting a fresh session in `/home/lucaswiman/personal/scrollprize` (GitHub repo `lucaswiman/stichos`, default branch `experiments`, HEAD `feff558`).

---

## 1. Published Artifacts & Live URLs

- **GitHub Repository (public):** https://github.com/lucaswiman/stichos (default branch `experiments`; remote `origin = git@github.com:lucaswiman/stichos.git`; clean squashed binary history, `.git` = `130 MB`)
- **GitHub Pages Site (deployed via `.github/workflows/deploy-pages.yml` from `site/`, `106 MB`):**
  - **Reports Index:** https://lucaswiman.github.io/stichos/
  - **Progress Report (2026-11-28):** https://lucaswiman.github.io/stichos/reports/2026-11-28-prognos-stichos/
  - **Interactive Whole-Scroll Explorer:** https://lucaswiman.github.io/stichos/viewer/
  - **14 Clean Full-Page `argus-v3` Scroll PDFs:** `https://lucaswiman.github.io/stichos/pdfs/<Scroll>.pdf` (`73.7 MB` total, `325` pages, black ink on white, physical wrap/spatial order)
- **Hugging Face Model Releases (public, `cc-by-nc-4.0`, verified `strict=True`):**
  - **`Prognos v1`:** https://huggingface.co/lucaswiman/prognos-v1 (`prognos_v1_wide_full3d.{safetensors,pt}` `17.84M` 2-soup + `prognos_v1_base_fast.{safetensors,pt}` `10.43M` 3-soup + 16-scroll SSL pretrained encoders `ssl16_wide_full3d_step30000` & `ssl16_base_fast_step20000`)
  - **`Stichos v1`:** https://huggingface.co/lucaswiman/stichos-v1 (`foldA.{safetensors,pt}` + `foldB.{safetensors,pt}`, `48 MB` each, with Scroll 1 OCR accuracy preview + HomerComp dataset DOI `https://doi.org/10.5281/zenodo.13825618`)

---

## 2. What Was Accomplished

1. **Transductive 16-Scroll SSL Pretraining + Zero-Leakage Benchmarks (`Prognos v1`):**
   - Replaced earlier curvature/relief pretraining (`plane_joint.py`, dropped after near-chance Scroll 1 ink ranking) with `EMAMomentumSSL` (`code/foundation/fast_ct_ops.py`): masked central high-pass + depth-gradient reconstruction (`45%` mask on `z=4..11`, weight `1.0`), EMA-teacher view invariance + VICReg floor (`0.25`), and Studio Z-polarity (`0.10`).
   - Streamed `319,305` fresh `320×320×16` slabs across `307/311` S3 segments directly into AWS Batch L40S (`30k` steps, `8.79 hr`, `$16.35`, `$0` egress).
   - Zero-leakage benchmark (zero `PHerc0841`/`PHerc1447` labels): `+0.0590` Macro AP over matched scratch (`0.6422 → 0.7012` single `wide_full3d` `soup3`; `0.7044 / 0.8336` cross-backbone blend), slightly edging published `argus-v3` on faint-ink `PHerc1447 w060` (`0.6432` single `base_fast` vs `0.6359`).
   - Production `Prognos v1` (`outputs/foundation/prod_all_labels/`): trained on 100% of all `3,674` human tiles across 4 scrolls (`PHerc0814`, `PHerc0841`, `PHerc0009B`, `PHerc1447`, sqrt balanced) + 6-scroll dense `reader-v2` pack.
   - **Honest visual finding:** Visually, `argus-v3` is still noticeably sharper and more continuous than `Prognos v1` across essentially every decoded scroll, so we dropped the 50/50 ensemble and defaulted the explorer & PDFs to `argus-v3` (at `Stichos`-focused Z-depth), keeping `Prognos v1` one keystroke away (`2`) for comparison.

2. **Label-Free OCR Depth Focusing (`Stichos v1`):**
   - `LetterSeg` (`code/letters_truth/letterseg.py`, `foldA` + `foldB`) trained purely on degraded HomerComp pages planted onto real scroll noise.
   - Demonstrated zero-shot Greek letter recognition on Scroll 1 (`site/assets/images/stichos_scroll1_ocr.jpg`, `code/viz/render_stichos_scroll1_ocr.py`).
   - Tile-shuffle arrangement contrast (`Stichos(P) = ctr(P) - mean(ctr(shuf_128(P)))`) + non-void CT masking + `±96 µm` search bound + empty-slab gate (`p99 >= 0.50`, `ink >= 0.5%`) automatically locks onto the true Z-plane and surface polarity (`up`/`down`).

3. **Full 311-Segment S3 Decode + 100% Uncropped Zero-Label Scrolls:**
   - Decoded all `311 / 311` public S3 segments across all `14` scrolls (`0` errors) on AWS Batch (`us-east-2`), then re-decoded all `20` cropped segments across the **5 strictly zero-label scrolls** (`PHerc0306B` + all `19` `PHerc1667` wraps, joining already-uncropped `PHerc0211`, `PHerc0343`, `PHerc0800`) at **100% full uncropped resolution** locally on GB10 (`code/foundation/redecode_uncropped_local.py`, `$0` AWS cost).
   - Fixed PyTorch 32-bit CUDA `F.pad` index limit on `>2.1B`-element wraps in both `code/foundation/eval_256_locked.py` and `code/foundation/infer_unread_scroll.py` (CPU `uint8` reflect padding + CPU batch slicing on `>1.5B`-element slabs).
   - Uncropping `PHerc1667` revealed major multi-column Greek text (`w018`: `208.8 cm²`, five consecutive columns, `argus-v3` `Stichos +0.269`; `w031`: `45.8 cm²`, `+0.254`; `w013`: `169.9 cm²`, `+0.240`; `w033`: `+0.220`).
   - Full-res local archive (git-ignored): `outputs/s3_full_decode_v1/` (`9.2 GB`, all `311` segments; `maps_u8.npz` also archived in S3 `models/s3_full_decode_v1/` with `STANDARD_IA`).

4. **Static Site, Explorer UX, & Clean Full-Page PDFs (`code/viz/build_s3_decode_site.py`):**
   - Landing page = Reports link list (`site/index.html`); dated progress report (`site/reports/2026-11-28-prognos-stichos/index.html`, authored by Gemini 4 Neon, directed by Lucas Wiman); companion 2-model interactive explorer (`site/viewer/index.html`, `28.4 MB` for `622` WebPs, pinch-to-zoom, 2-finger trackpad pan, 60 FPS cached rendering, rotation-aware camera, no obstructing Z-boxes, sorted zero-label scrolls first).
   - All 14 PDFs (`73.7 MB`) are clean full-page black-ink-on-white `argus-v3` scroll plates (up to `2200 px` matching each wrap's natural aspect ratio, wrap-ordered, cover index on p.1).

---

## 3. Infrastructure & Environment Status

- **All GPUs & AWS Idle (`$0/hr`):** Local DGX Spark GB10 idle; `mcr.local` idle; AWS Batch `minvCpus=0` with `0` running EC2 instances.
- **AWS Profile:** `scrollprize-runner` (non-expiring scoped IAM user in `~/.aws/credentials`, `us-east-2`; no `iam:*`, no `ec2:RunInstances`).
- **Hugging Face Auth:** Logged in as `lucaswiman` (fine-grained write token via `.venv/bin/hf auth login`).
- **Local Staging Cleanup (optional):** `outputs/hf_release/` (`~650 MB`, untracked/git-ignored) can be deleted anytime now that both HF repos are uploaded.
- **GB10 Triton + `torch.compile` env vars (from `AGENTS.md`):**
  ```bash
  C_INCLUDE_PATH=/home/lucaswiman/.local/share/uv/python/cpython-3.12.16-linux-aarch64-gnu/include/python3.12 \
  TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache
  ```
- **Local site preview:** `python3 -m http.server -d site 8766` (rebuild after edits via `MPLCONFIGDIR=/tmp/mpl .venv/bin/python code/viz/build_s3_decode_site.py --skip-pdfs`).

---

## 4. Key Files Map

| Path | Purpose |
| --- | --- |
| `code/foundation/infer_unread_scroll.py` | End-to-end single-segment CLI (local or live S3, `Stichos` autofocus + `Prognos` + `argus-v3`) |
| `code/foundation/redecode_uncropped_local.py` | Resumable fast 16Z uncropped local GB10 decoder for full wraps |
| `code/cloud/pretrain_16scroll_256_job.py` | AWS Batch 16-scroll SSL pretraining with async S3 ring-buffer streamer |
| `code/cloud/infer_all_s3_scrolls_job.py` | Sharded AWS Batch worker across `code/cloud/s3_16scroll_manifest.json` |
| `code/cloud/release_hf_v1.py` | Stages, round-trip verifies (`strict=True`), and uploads `prognos-v1` & `stichos-v1` to HF |
| `code/letters_truth/letterseg.py` | `Stichos` (`LetterSeg`) architecture & synthetic-on-noise training |
| `code/viz/render_stichos_scroll1_ocr.py` | Generates Section 1 Scroll 1 zero-shot OCR accuracy figure |
| `code/viz/build_s3_decode_site.py` | Generates `site/` (landing index, dated report, 2-model explorer, 14 full-page PDFs) |
| `.github/workflows/deploy-pages.yml` | GitHub Actions Pages deploy (triggers on `experiments` or `main` changes to `site/**`) |

---

## 5. Recommended Next Directions

1. **Close the visual sharpness gap between `Prognos` and `argus-v3`:** Diagnose why `Prognos` matches/beats `argus-v3` on `w060` AP while producing more fragmented strokes visually on unseen scrolls (test `argus-v3`-style input/loss/multi-scale decoder, `PHerc1667`/`PHerc0343` diagnostic overlays, or higher-resolution `2.4 µm` native-pitch input path).
2. **Label-free test-time adaptation (`Stichos`-guided):** Use `Stichos` stroke/letter-center signals (or `argus-v3` + `Stichos` consensus) to adapt `Prognos` directly on unread target scrolls without any human labels.
3. **Uncrop additional high-interest scrolls:** Currently all 5 strictly zero-label scrolls are 100% uncropped (`0/28` cropped), while `192` large segments on the other 9 scrolls (e.g., `PHerc0172`, `PHerc0139`, `PHercParis4`) still have the `6144 px` center-crop from the initial AWS sweep.
4. **Update `lucaswiman.github.io` main blog:** User intentionally held off linking `stichos` from `lucaswiman.github.io` until ready.
