# Blind passage and stroke review with Terra

The fixed three-way search gave Terra 30 distinct frames. It approved zero, abstained on 28 and rejected two. On two clear Paris 4 control frames it approved both and drew five letters. A fresh Terra call approved all five individual drawings and rejected all five displaced copies. The results support using this prompt to verify well-resolved strokes. Sensitivity to faint passages remains unmeasured. [Frame decisions](runs/898acaaaec450ccf/reviews.json) · [Letter decisions and local measurements](verifications/be0baf5cfee7c16b/checks.json)

## Fixed frame search

Each method selected ten frames across the 2,087 archived frames. Within each ranking, a selected 1,024 px square excluded any other overlapping square on that segment. The model received two registered 9.6 µm ink maps, Argus and ink9um128, and the passage-review prompt. It saw no scroll identity, filenames, coordinates, ranking information, annotations, or other decisions. Mirrored pairs give identical API inputs. An approval requires drawings of at least two neighbouring shapes with distinctive strokes visible in both maps. The model returns an explicit abstention for insufficient evidence. [Run manifest and exact prompt](runs/898acaaaec450ccf/manifest.json)

| Ranking | Approve | Abstain | Reject |
|---|---:|---:|---:|
| LetterSeg arrangement contrast | 0 | 9 | 1 |
| Mean Argus ink | 0 | 10 | 0 |
| High-pass Argus–ink9um agreement | 0 | 9 | 1 |

The two detectors often agreed on a bright patch while leaving a bend or junction indistinct in the second view. The 30 verdicts therefore give no basis for choosing a winning ranker. This run has no registered winning-passage coordinates and supplies no passage-recall estimate.

## Controls and trace placement

| Input | Outcome |
|---|---|
| Two Paris 4 frames chosen to contain annotated letters | Both approved, with three and two traced letters |
| The same frames jointly shuffled in 32 px blocks | Both rejected |
| Blank pair | Rejected |
| PHerc1447 w058 raw Argus and archived step-50 extend, each paired with the same ink9um crop | Both abstentions |

The w058 stress crop was selected for a large increase in predicted ink among highly supervised windows. The adapted checkpoint had previously raised the OCR score while decreasing ink-label precision. A single abstention on each rendition gives no estimate of the reviewer's ability to distinguish good and degraded maps. [Archived stress test](../adaptation_stress.md)

For each of the five drawings, the verifier received the two raw images and a third image containing only one proposed trace. It saw the proposed and displaced copies in separate calls, with the two raw images held identical. Displacement was 224 px within the frame. On the unshown, registered volumetric ink prediction, mean intensity under the five-pixel-wide traces was **0.723 at the proposed positions and 0.074 after displacement** on a 0–1 scale, weighting each letter equally. Two of the five proposed traces had human supervision, with over 99.9% of their traced pixels on annotated ink. The other three had no supervised pixels. These five drawings come from two clear frames and both API stages used the same model. [Paris 4 first overlay](runs/898acaaaec450ccf/d971d0d5e59c7dd7.png) · [Second overlay](runs/898acaaaec450ccf/6c2c0f50a1098232.png)

## Reproducing and changing the prompt

From the repository root, run the frame reviewer and give its printed results path to the per-letter verifier. Both use the OpenAI Responses API, default to `gpt-6.1-terra`, and read the key from `~/.secrets/OPENAI_API_KEY`. Both accept `--model` and `--prompt`. Changing prompt contents creates a distinct run. The cache keys include model, prompt, schema, and image content. Replaying this study with network requests disabled reproduced every decision from the cache.

```bash
.venv/bin/python -I code/unread/review_frames.py
.venv/bin/python -I code/unread/verify_traces.py \
  outputs/depthscan/terra_review/runs/898acaaaec450ccf/reviews.json --displaced-controls
```

Use `review_frames.py --controls-only --prompt path/to/prompt.txt` to compare prompt versions. Reserve further labelled crops for testing after tuning. Use `--pair A.npy B.npy --x X --y Y` to review a registered frame from another surface. The verifier can also take externally generated letter drawings in the same `frames[].letters_frame_xy` format. Each letter is a list of polylines of local pixel coordinates. Add the frame origin to recover map coordinates. [Passage prompt](../../../code/unread/prompts/passage_review_v1.txt) · [Verification prompt](../../../code/unread/prompts/letter_verification_v1.txt)
