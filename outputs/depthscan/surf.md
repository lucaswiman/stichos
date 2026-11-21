### Published surface prediction vs the published surface (PHerc. 1447, w058 window)

a) Share of pixels where the prediction is on, per depth plane: peaks (> 0.15) at k = [-81, -64, -55, -51, -44, -40, -23, -10, 1, 11, 25, 34, 38, 45] planes of 9.6 um; overall mean 0.208, at k = 0: 0.335.

b) A predicted sheet within +-10 planes of the published surface exists for 93.3% of pixels. Its centre sits at +0.5 planes (5/25/75/95%: -8.0 / -2.5 / +2.5 / +7.5), i.e. +5 um; predicted thickness median 3 planes.

c) argus on 16 planes centred per pixel on a surface (256 px tiles, no augmentation; AUC / AP against the w058 human labels; letter score = mean of 55 frames of 1 cm):

| Surface used for depth | order | ink share | AUC | AP | letter score A / B | frames >= 0.15 |
|---|---|---|---|---|---|---|
| published surface (k = 0) | up | 0.158 | 0.860 | 0.741 | +0.054 / +0.058 | 15% |
| published surface (k = 0) | down | 0.331 | 0.480 | 0.219 | -0.011 / -0.033 | 0% |
| surface prediction, nearest sheet | up | 0.169 | 0.862 | 0.739 | +0.057 / +0.069 | 11% |
| surface prediction, nearest sheet | down | 0.296 | 0.484 | 0.221 | -0.026 / -0.040 | 0% |
| surface prediction, shifted -4 planes | up | 0.145 | 0.810 | 0.652 | +0.057 / +0.047 | 7% |
| surface prediction, shifted +4 planes | up | 0.151 | 0.858 | 0.738 | +0.053 / +0.061 | 15% |
| surface prediction, shifted -8 planes | up | 0.053 | 0.619 | 0.390 | -0.005 / -0.010 | 0% |
| surface prediction, shifted +8 planes | up | 0.077 | 0.745 | 0.570 | +0.002 / +0.008 | 2% |

