# Which transformer can recover ink from scroll CT?

The first architecture to clear the project's low-label scale-up criterion was a **3D vision transformer trained to predict the CT around a visible rectangle on a flattened papyrus sheet**. Its low-label ink average precision (AP) increased from 0.232 to 0.277 on PHerc0841 and from 0.267 to 0.289 on PHerc1447. The comparison pairs the same transformer, donor labels, batches and random seeds. Both scrolls improved in all three seeds. The largest full-label decline was 0.0007 AP. [Original decision rule](../../SCROLL_FOUNDATION_MODEL.md) · [Complete primary results](transformer_results.md) · [Comparison figure](transformer_transfer.png)

## Architecture and data

The model uses nonoverlapping 8 × 8 × 8 CT patches, a learned linear projection to 192 dimensions, fixed 3D sinusoidal positions and six global self-attention blocks with six heads. The encoder contains 2,768,064 parameters. During pretraining a two-block decoder predicts the exterior CT using only tokens from the observed central 48 × 48 rectangle. The experiment uses the original 16 × 128 × 128 sheet stack and scores selected pixels in an exterior band. CT intensities are normalized from the observed region. For ink fine-tuning, the decoder is replaced by a learned head that combines the two ordered depth tokens per in-plane position and predicts a dense 8 × 8 tile. [Encoder and decoder](../../code/foundation/transformer_model.py) · [Outpainting masks and training](../../code/foundation/train_transformer.py)

The primary surface pretraining set contained 1,152 unlabelled crops from six source specimens. The independent missing-cube task used 2,448 training cubes from 32 catalogue scroll records and 473 cubes from separate chunks for source validation. Both targets and PHerc1451 were excluded from newly trained models' pretraining. Ink labels came from PHerc0814 and PHerc0009B. Low supervision was one region per donor (64 crops total), and full supervision was ten per donor (617 crops). PHerc0841 and PHerc1447 contributed seven and seventeen spatial evaluation blocks. Their marked-pixel ink prevalence was 0.238 and 0.269. [Shared evaluation coordinates](manifest.json)

## What transferred to ink

| Comparison | Low-label mean AP change vs its own scratch model | Seeds improving both scrolls |
|---|---:|---:|
| 8³ tokens, rectangular outpainting | +0.034 | 3 of 3 |
| 4 × 8 × 8 tokens, rectangular outpainting | +0.026 | 1 of 3 |
| 8³ tokens, missing 16³ cube in a 48³ volume | +0.005 | 1 of 3 |
| 8³ tokens, alternating cube and surface tasks | +0.014 | 2 of 3 |
| Local attention on 4³ subtokens merged into 8³ parents, alternating tasks | −0.025 | 0 of 3 |
| 4 × 8 × 8 tokens with learned depth weights and the original CT profile | +0.027 | 1 of 3 |

Thinner surface tokens preserve four positions across the sheet thickness and double the global sequence length. The nested model instead attends locally to eight 4³ subtokens before merging them. Both joint models learned to distinguish real from mismatched CT context. Their ink scores were close to one another. In the separate dense-head comparison, adding a raw CT profile helped on PHerc1447 with few labels, while learned depth weighting alone performed worse there than uniform weighting. The DGX ran surface/cube and readout comparisons. The RTX 4060 Ti ran the two joint architectures. The Intel CPU computed spatial intervals and evaluated joint checkpoints against photographed ink. [Joint model comparison](joint_transformer.md) · [Independent joint-model evaluation](joint_optical.md) · [Depth readout ablations](transformer_depth.md)

For context, the historical supervised reader trained with a larger label set from the same two donors scored 0.384 / 0.357 on the same primary regions. Published Argus scored 0.851 / 0.674 with different training exposure. These are reference scores at different training budgets. [Donor-only reader](donor_reference.json) · [Argus on the common target pixels](surface_results.md)

## Full-label training duration

At 400 updates, each of 617 full-budget donor crops was sampled about five times, whereas each of 64 low-budget crops was sampled about fifty times. The 4060 Ti continued the six existing full-budget cubic checkpoints to 3,856 total supervised updates. Starting from the original weights, resetting AdamW and using a lower learning rate improved outpainting from **0.241 / 0.266 to 0.326 / 0.281 AP**. Its gains over scratch at the same final schedule were **+0.014 / +0.018**, with both spatial intervals spanning zero. The starting models reproduced the original AP to within 0.00002 on the remote host. Longer fine-tuning improved the absolute result most clearly on PHerc0841. [Full-label continuation and per-seed outcomes](transformer_full_schedule.md) · [Full-label ink checkpoint, seed 0](transformer_full_schedule/outpaint_0_plus3456.pt)

## Scale-up on the unlabelled corpus

After selecting cubic outpainting on the two rolled targets, we crossed source coverage with pretraining duration. The broader mixture drew half its examples from registered surfaces and half from 1,516 additional tissue slabs across all 32 eligible CT records. Slabs came directly from a scanner plane chosen to approximate local papyrus orientation. They have lower geometric fidelity than a registered sheet. The update budgets were 1,600 and 6,400. The original low-label AP of **0.277 / 0.289** became **0.279 / 0.267** with added sources alone, **0.267 / 0.272** with more updates alone, and **0.280 / 0.290** with both changes. The expanded long run reached **0.229 AP** on the optical fragment, compared with **0.262** for the original. This follow-up used the original target scrolls again, and the four choices describe this bounded training regime. [Scale-up with paired controls](transformer_scale.md)

## What the positive result localizes

On the independently photographed exposed fragment PHerc. Paris 2 Fr 47, the original low-label cubic outpainting model scored **0.262 AP aligned, 0.190 after a 1.24 mm shift, and 0.221 for aligned scratch**. Its aligned advantage over the shift was +0.072 (95% spatial interval +0.007 to +0.152). Its gain over aligned scratch was +0.041 (−0.010 to +0.112). Full-budget outpainting gave 0.196 aligned versus 0.195 shifted. The depth order was fixed before evaluation, and its physical sign relative to the donor stacks is uncertain. [Photographic benchmark](transformer_fragment.md)

On the two rolled scrolls, displacing the low-label outpainting predictions by 16 pixels (about 154 µm) within the same crop changed AP by only **0.000 and 0.001**. The independent Argus reference lost **0.042 and 0.024** on exactly the same pixels after the same shifts. The outpainting gain supports ranking ink-bearing regions. The spatial controls do not establish recovery of individual strokes. [Within-crop alignment and positive control](transformer_alignment.md)

## What informed the tokenizer choices

The published scroll DINOvol encoder uses 8³ tokens on roughly 2.4 µm CT. An 8³ token spans about 19 µm there and 77 µm at 9.6 µm. Volumetric masked-autoencoder studies motivate testing patch shape separately from mask size. Work on hierarchical 3D transformers motivates fine local tokens merged before expensive global attention. These were tested as separate changes on scroll data. [Primary-source review](transformer_tokenization.md) · [Paris 4 methods](https://scrollprize.org/pdf/main.pdf) · [Swin UNETR](https://arxiv.org/abs/2111.14791)

We also tested the released DINOvol PS6 and PS8 on identical measured 120³ native CT cubes, fitting separate ink prototypes from exactly the same Paris 4 donor pixels. On the buffered PHerc0841 mesh at the fixed offset, PS6 and PS8 scored 0.256 and 0.257 AP. PS6 used windowed attention, different training crops and fewer pretraining updates, so the comparison cannot isolate token size. [Matched native-CT experiment and checkpoint provenance](dinovol_patch_results.md)

## Use the trained transformer

The default ink checkpoint uses seed 0 of the original cubic outpainting experiment with the low donor budget. The reported primary means above use all three seeds. The command accepts a measured 128 × 128 × 16 CT array or a batch of them, in height, width, signed-depth order, and writes dense uncalibrated ink logits. Its default checkpoint reproduced the stored GPU predictions exactly on the eight evaluation stacks checked. [Ink-tuned weights](transformer_run/outpaint_0_low_tune.pt) · [Self-supervised encoder and decoder](transformer_run/outpaint_0_ssl.pt)

```bash
.venv/bin/python -I code/foundation/predict_transformer.py measured_ct.npy ink_logits.npy
```

## Reproduce the comparisons

These commands use the fixed input manifest and the prepared native cube corpus from the [earlier foundation experiments](experiment_summary.md). The scale preparation also writes the locked surface-validation slabs for export to another host. The remote snapshot held copyable arrays under `/tmp/scrollprize-data/` and used an x86-64 CUDA 12.4 PyTorch environment.

```bash
.venv/bin/python -I code/foundation/train_transformer.py
.venv/bin/python -I code/foundation/transformer_depth.py
.venv/bin/python -I code/foundation/scale_outpainting.py
.venv/bin/python -I code/foundation/train_joint_transformer.py --output-root /tmp/scrollprize-joint-replay --time-matched
.venv/bin/python -I code/foundation/report_transformer.py
.venv/bin/python -I code/foundation/report_transformer_depth.py
.venv/bin/python -I code/foundation/transformer_alignment.py --include-scale --include-schedule
```

The joint-run archive preserves the training sources used by the RTX 4060 Ti. The original checkpoint, data and code hashes for supervised continuation are in its protocol. [Exact joint training sources](joint_training_source.tar.gz) · [Remote data manifest](transformer_input.sha256) · [Supervised continuation protocol](transformer_full_schedule/protocol.json)
