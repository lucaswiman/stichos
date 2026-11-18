### E6 post hoc (not pre-registered): agreement with labels vs how legible the baseline map is (code/scoring_eval/addenda/e6_posthoc.py)

```
configs 23 frames 48
per scroll: mean baseline D2 / mean baseline AP / concordance
  0814: D2 -4.51  AP 0.586  concordance 0.581 (222)  frames with base D2>0: 0/16
  0841: D2 -3.77  AP 0.623  concordance 0.902 (234)  frames with base D2>0: 0/16
  0009B: D2 -4.32  AP 0.557  concordance 0.658 (225)  frames with base D2>0: 0/16
frames split by baseline D2 (thirds of 16):
  top: base D2 -3.18 (range -4.10..-1.58), base AP 0.637, concordance 0.804 (230); at |dAP|>=0.03: 0.841 (176); scrolls {np.str_('0009B'): np.int64(3), np.str_('0814'): np.int64(4), np.str_('0841'): np.int64(9)}
  middle: base D2 -4.41 (range -4.69..-4.12), base AP 0.568, concordance 0.718 (220); at |dAP|>=0.03: 0.745 (161); scrolls {np.str_('0009B'): np.int64(8), np.str_('0814'): np.int64(4), np.str_('0841'): np.int64(4)}
  bottom: base D2 -5.02 (range -5.52..-4.69), base AP 0.560, concordance 0.547 (223); at |dAP|>=0.03: 0.531 (160); scrolls {np.str_('0009B'): np.int64(5), np.str_('0814'): np.int64(8), np.str_('0841'): np.int64(3)}
frames split by baseline AP (thirds):
  top: base AP 0.693, base D2 -3.78, concordance 0.779 (231)
  middle: base AP 0.583, base D2 -4.36, concordance 0.766 (222)
  bottom: base AP 0.490, base D2 -4.47, concordance 0.694 (209)
all frames, |dAP|>=0.01: 0.774 (217)
all frames, |dAP|>=0.02: 0.793 (188)
all frames, |dAP|>=0.03: 0.813 (166)
all frames, |dAP|>=0.05: 0.840 (125)
per-frame Spearman(D2, AP) over configs: mean 0.30; frames with base D2>-3: 0.64 (n=4); base D2<=-3: 0.27 (n=44); corr(rho, base D2) = 0.37
```

Reading: no frame in this test bed has a baseline D2 above 0 (range -5.5 to -1.6; the Scroll 1 baseline in E4 averaged +5 to +7). Concordance with labels rises with baseline D2: 0.55 in the bottom third of frames, 0.72 in the middle, 0.80 in the top third. Where the map is illegible blobs, D2 is at chance and prefers smoother maps (scale 0.5). This is one data set, post hoc.
