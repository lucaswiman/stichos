### T1 addendum: +12-layer depth shift, frame by frame (maps: E4 base128 vs E3 pred_zshift12, both stride 128)

Pooled label AP is flat (0.8979 unshifted, 0.8968 shifted), but that is an average of frames that gain and frames that lose.
48 of 64 one-centimetre frames have enough labels (they overlap heavily, so the effective sample is a handful of independent frames).

- dAP (shifted minus unshifted): mean -0.003, SD 0.025, range -0.051 to +0.035. Shift better in 23 frames, worse in 25. With |dAP| >= 0.03: better in 2, worse in 10.
- D2 follows the per-frame label change: Spearman(dD2, dAP) = +0.67 (blur 0) and +0.70 (blur 5.12). Sign agreement with labels: 27/36 at |dAP| >= 0.01, 23/27 at >= 0.02, 10/12 at >= 0.03 (blur 0).
- Blind Fable judge (E3 pairs, 32 shifted-vs-unshifted): prefers unshifted in 19/32; agrees with labels in 14/19 frames with |dAP| >= 0.01.

Reading: the earlier "different, not worse" holds only for the pooled number. Locally a 12-layer shift moves AP by up to 0.05 either way (the joint-unroll window R0 lost 0.037), and D2 identifies which frames gained and which lost. Code: code/scoring_eval/addenda/zshift_{frames,cmp,d2}.py; data T1/zshift_frames.json, T1/zshift_d2.json.
