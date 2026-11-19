| run | HOLD label AP at 0/10/25/50/100 | picked by Idea 5 | picked by Idea 5 control, ImageNet backbone | picked by current scorer |
|---|---|---|---|---|
| i5_s0 | 0.606 / 0.608 / 0.569 / 0.561 / 0.572 | step 50 (-0.045) | step 10 (+0.002) | step 50 (-0.045) |
| i5_s1 | 0.606 / 0.605 / 0.534 / 0.483 / 0.481 | step 50 (-0.123) | step 100 (-0.124) | step 100 (-0.124) |
| i5cons_null_s0 | 0.606 / 0.590 / 0.547 / 0.524 / 0.502 | step 10 (-0.016) | step 0 (+0.000) | step 10 (-0.016) |
| i5cons_s0 | 0.606 / 0.589 / 0.588 / 0.635 / 0.606 | step 50 (+0.029) | step 10 (-0.016) | step 50 (+0.029) |
| i5cons_s1 | 0.606 / 0.628 / 0.595 / 0.578 / 0.614 | step 10 (+0.023) | step 10 (+0.023) | step 10 (+0.023) |
| i5cons_s2 | 0.606 / 0.563 / 0.596 / 0.599 / 0.642 | step 10 (-0.043) | step 0 (+0.000) | step 100 (+0.036) |
| i5cons_s3 | 0.606 / 0.592 / 0.609 / 0.611 / 0.650 | step 100 (+0.044) | step 0 (+0.000) | step 10 (-0.014) |
| pl_s0 | 0.606 / 0.634 / 0.651 / 0.672 / 0.677 | step 100 (+0.071) | step 100 (+0.071) | step 100 (+0.071) |
| pl_s1 | 0.606 / 0.638 / 0.654 / 0.677 / 0.640 | step 25 (+0.048) | step 25 (+0.048) | step 100 (+0.034) |

Idea 5 gradient + coarse agreement (4): fixed step 100 +0.022; best possible +0.033; picked by Idea 5 +0.013; picked by Idea 5 control, ImageNet backbone +0.002; picked by current scorer +0.019
Idea 5 gradient alone (2): fixed step 100 -0.079; best possible +0.001; picked by Idea 5 -0.084; picked by Idea 5 control, ImageNet backbone -0.061; picked by current scorer -0.085
pseudo-labels (2): fixed step 100 +0.053; best possible +0.071; picked by Idea 5 +0.059; picked by Idea 5 control, ImageNet backbone +0.059; picked by current scorer +0.053
scrambled-input control (1): fixed step 100 -0.103; best possible +0.000; picked by Idea 5 -0.016; picked by Idea 5 control, ImageNet backbone +0.000; picked by current scorer -0.016
