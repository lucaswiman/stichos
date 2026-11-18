# Suggestions: automating the hand-labeling step

## Verdict

Luna as a per-component letter judge looks unpromising, and I would stop iterating on that framing. The target "reproduce his hand labels" is also probably the wrong one. The cheapest route to an automated pipeline is likely no LLM at all: distil the 2 µm teacher into the 9 µm student, with labels built by hysteresis thresholding plus a background halo. The first thing to settle is whether his labels beat that baseline downstream, which nothing in the pilots measures yet.

What I based this on: `score_out1.json` for `train_a`, `train_a05` and `train_b`, the prompts in `luna_run.py`, and three of the side-by-side images. I did not read his write-up or repo, and I ran nothing.

Observations from those files that drive the ranking:

- **Rejections are almost always wrong.** In `train_a`, of the pixels Luna flipped from ink to background that he had labeled, 3.5% were his background (5,170 vs 142,285 his ink). The kappa drop to 0.53 is nearly all this.
- **Luna does not discriminate.** Letter rate is 27% on his-ink components (n=48) and 33% on his-background components (n=6, so weak on its own), and the mirror control agrees.
- **The framing penalises fragments.** At `t_hi` = 0.87 a component is a piece of a letter, and the prompt's false-positive list ("roundish isolated blobs") describes exactly such pieces.
- **The prompt concedes orientation.** It says the patch "may be rotated or mirrored"; the T in `814-wide-...-r000004_c0` sits at about 45°. Vision models read rotated script badly.
- **The crops hold one or two letters.** In the three images I viewed, I could pick out the T and the sigma only after seeing his label. Many neighbouring blobs are ambiguous at that crop size.
- **His labels have a specific style.** Each is a smooth fixed-width stroke over one chosen clear letter, with a background halo around it and everything else unlabeled. Inside the halo he marks some teacher-positive blobs as background, so he does remove false positives locally.

## Ranked suggestions

### 1. Measure the downstream student, not agreement with his labels
- **Idea:** Train the 35M hybrid net from the same initialisation on four label sets: his labels (C); thresholded teacher with an ignore band (A); soft teacher probabilities as targets; and the hysteresis labels from item 2. Score on a held-out scroll.
- **Why:** Agreement with C is only measured on the small area he painted, and it rewards copying his style. If A or soft distillation trains a student as good as C does, the labeling step needs no automation.
- **Cheap test:** 2,000 updates per arm is about 20 minutes each at 0.6 s per update. Score AP against the 2 µm teacher on a held-out scroll and against his held-out labels; report both, since the second favours C.
- **Kills it:** Nothing kills the measurement. If C beats every automatic arm by a clear margin on both scores, his labels carry real information and items 2 and 3 become the main line.

### 2. Rule-based labels in his style: hysteresis, redraw, halo
- **Idea:** Seed ink at teacher > 0.87 and grow each seed through connected pixels above about 0.4. Optionally skeletonise and redraw at his brush width. Mark a ring of roughly one stroke-to-letter width around the ink as background, and leave everything else unknown.
- **Why:** This fixes the fragmentation directly (the sigma's lower arc and the T's stem connect to their seeds) and reproduces the halo. It addresses recall and extent, which is where his labels add value.
- **Cheap test:** CPU only, minutes, on the 12 regions with the existing `score_hr.py`. Sweep the low threshold.
- **Kills it:** Ink recall stays under about 0.6, or precision falls below about 0.9, at every low threshold.

### 3. Learn his labeling policy with a tiny 2D network
- **Idea:** Train a small 2D U-Net from the teacher probability map (plus the 9 µm render if useful) to his three-class labels: ink, background, unknown. Apply it to unlabeled regions of the same scrolls.
- **Why:** This is the literal automation of his step. It learns his selection of clear letters, his stroke smoothing and his local false-positive removal from his own examples, without needing any model to recognise Greek.
- **Cheap test:** Train on his train-split regions, score on held-out regions, split by scroll. Minutes of training.
- **Kills it:** Held-out kappa or recall is no better than item 2. Because it can add ink where the teacher is low, restrict its ink output to pixels with teacher above the low threshold.

### 4. Upper-bound probe before any more Luna work
- **Idea:** Take 30 whole-letter candidates with known answers. Show the same image to a top-tier vision model and to a person who has not seen his labels.
- **Why:** If neither can tell letters from blobs on that input, no prompt change will make Luna do it, and the input is the problem. This bounds the whole LLM line for about a dollar.
- **Cheap test:** 30 calls to a strong model plus 15 minutes of a person's time. Include mirrored and block-shuffled controls (`block_shuffle` already exists).
- **Kills the LLM line:** The strong model is under about 80% correct, or shows no gap between upright and mirrored.

### 5. Confidence from agreement instead of from semantics
- **Idea:** Label ink only where the teacher is stable across flips, rotations, small shifts and depth offsets, and where the 9 µm student also agrees. Add two physical checks: the signal should peak at the sheet surface in depth, and should not repeat at the same position on the adjacent winding.
- **Why:** Teacher errors that matter are likely unstable under these perturbations, and this needs no shape judgement. It also gives the false-positive mitigation the prize rules ask for in a form that is easy to defend.
- **Cheap test:** Teacher inference is 1–2 minutes per region. Compute the variance across 4–8 views on a few regions and check whether it predicts teacher errors against his labels.
- **Kills it:** Variance has AUROC near 0.5 for teacher error.

### 6. If the LLM stays, have it transcribe deskewed lines
- **Idea:** Estimate text orientation without the LLM (projection profile or Radon transform), rotate upright, crop one to three full lines, scale letters to 60–100 px, and invert to dark on light. Ask for a transcription with a confidence per letter. Take pixels from the teacher inside letters that get the same reading across three small shifts.
- **Why:** Naming letters in context is what these models are trained to do; judging outlined fragments is not. Never let an LLM verdict create a background label: map rejections to unknown.
- **Cheap test:** Render known Greek text with ICDAR glyphs, degrade it to resemble teacher maps, and plot Luna's character accuracy against degradation. Then run 10 real lines upright and mirrored.
- **Kills it:** Under about 50% character accuracy at realistic degradation, or mirrored lines are "read" as confidently as upright ones.

### 7. Count the human cost, then consider one click per letter
- **Idea:** Use `survey_labels.py` to count the letters he painted. Build a tool where a person clicks a letter and hysteresis (item 2) fills in the pixels and halo.
- **Why:** If he painted a few thousand letters or fewer, clicking them takes an hour or two, and full automation saves little. Picking regions where student and teacher disagree makes each click worth more.
- **Cheap test:** Simulate clicks from the centroids of his labeled letters and score the resulting labels against his.
- **Kills it:** Simulated one-click labels fall well short of his on recall, meaning the painting itself carries the value.

### 8. Use the letter detector as a selector, never as a generator
- **Idea:** For the parallel handwriting-detector work, let it choose which teacher-supported regions to trust. Do not let it add or complete ink.
- **Why:** A shape prior that paints strokes is the hallucination mechanism the prize rules target. A prior that only selects among pixels the teacher already supports is defensible. The domain gap from photographed papyri to blobby prediction maps is large; fine-tuning on crops of his labeled letters may matter more than augmentation.
- **Cheap test:** Run the detector on teacher maps for his labeled letters and on block-shuffled versions.
- **Kills it:** Detection rate on his letters is under about 50%, or shuffled maps get similar scores.

### 9. Places where an LLM or VLM has more leverage
- **Region triage:** Ranking renders by "does this show lines of text" at low zoom is an easier vision task, though line periodicity in an FFT may do it without a model.
- **Output validation:** Run the final PHerc 211 predictions through transcription with mirrored and shuffled controls, and score candidate readings with a Greek language model against those controls. That is direct evidence against hallucination.
- **Cheap test:** 20 renders with and without text for triage; one predicted column with controls for validation.
- **Kills it:** Triage is no better than the FFT score; controls score as plausible as the real output.

## Order I would run them
Items 2 and 4 today (both under an hour), item 1 overnight, then decide. Do not pseudo-label PHerc 211 itself at any stage; that breaks the no-overlap rule.
