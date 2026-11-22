# Which heads does the small transformer’s ink reader use?

Replacing the three heads with the best donor ink probes changed held-out average precision (AP) by less than 0.001 on both scrolls. A second search selected heads that the reader relied on most on the donors. Their removal hurt ranking on PHerc0841 and slightly improved ranking on PHerc1447. The original reader itself had AUROC of 0.508 and 0.475 on these scrolls, which limits what can be inferred about ink information elsewhere in the encoder.

## Head replacement

We used all six blocks and six heads per block in each of three frozen, outpainting-pretrained encoders, plus the three matched random encoders. We retained each model’s original donor-trained dense ink classifier. For every head, we estimated its average 32-dimensional weighted value separately at each of the 512 token positions from 96 donor adaptation crops. We replaced the chosen head’s output immediately before the block’s attention output projection and reran the remaining network. This preserves the head’s usual depth and in-plane position dependence. A second intervention displaced the head’s output by two token columns within each crop and depth plane.

We selected candidate triples independently in each seed by either donor probe AP or the loss of fixed-reader AP under single-head replacement on held-out donor regions. For each triple we sampled other triples with exactly the same layer counts. Target AP used the central 64 × 64 marked regions. Positive AP loss indicates that the reader depended on information removed by the intervention. Positive excess loss indicates more dependence on the selected heads than on the matched controls.

| Target | Candidate selection | Intervention on three heads | AP loss | Mean control loss | Excess loss [95% spatial interval] |
|---|---|---|---:|---:|---|
| PHerc0841 | Ink probe | Donor mean | −0.00089 | −0.00053 | −0.00036 [−0.00071, +0.00020] |
| PHerc1447 | Ink probe | Donor mean | −0.00062 | −0.00037 | −0.00025 [−0.00065, +0.00007] |
| PHerc0841 | Donor ablation | Donor mean | +0.00315 | −0.00332 | +0.00647 [+0.00064, +0.01438] |
| PHerc1447 | Donor ablation | Donor mean | −0.00087 | −0.00104 | +0.00018 [−0.00474, +0.00527] |
| PHerc0841 | Donor ablation | 16-pixel displacement | +0.00076 | −0.00075 | +0.00150 [−0.00131, +0.00417] |
| PHerc1447 | Donor ablation | 16-pixel displacement | −0.00006 | +0.00066 | −0.00072 [−0.00180, +0.00055] |

In the random encoders the same donor ablation search produced excess losses of +0.00294 on PHerc0841 and +0.00003 on PHerc1447. The pretrained probe winners lost at most 0.00008 AP in absolute value when replaced individually, averaged across seeds within each target. The pretrained causal winners were in block 0 in all three seeds, with head indices 5, 0 and 2 respectively (zero-based). The donor’s sensitivity to early features did not reproduce as a useful stroke-localization effect on both target objects.

Each of the 500 paired resamples draws whole 1,024-pixel spatial blocks within a target, sharing draws across seeds, candidates, and controls. PHerc0841 has seven blocks and PHerc1447 has 17. Intervals are descriptive for these fixed targets and these sampled controls. The main calculations use the original bfloat16 inference convention. In a separate float32 replay, the excess AP losses for the causal triples were +0.00652 and +0.00018. The unmodified bfloat16 replay differed from the archived logits by at most 0.01563 across the six checkpoints.

## Reproduction

From the repository root, run the probe first to write the donor rankings, followed by the two intervention phases and the summaries.

```sh
.venv/bin/python -IB code/foundation/ink_head_probe.py
.venv/bin/python -IB code/foundation/ink_head_intervene.py select
.venv/bin/python -IB code/foundation/ink_head_intervene.py test
.venv/bin/python -IB code/foundation/ink_head_intervention_report.py
.venv/bin/python -IB code/foundation/ink_head_precision.py
```

[Protocol](intervention_protocol.md) · [All effects, control comparisons and head IDs](intervention_summary.json) · [Float32 scores](intervention_fp32.json) · [Single-head linear probes](probe_report.md)
