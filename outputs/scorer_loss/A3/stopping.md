| run | HOLD label AP at 0/10/25/50/100 | picked by Idea 5 | picked by Idea 5 control, ImageNet backbone | picked by current scorer |
|---|---|---|---|---|
| i5_s0 | 0.606 / 0.608 / 0.569 / 0.561 / 0.572 | step 50 (-0.045) | step 10 (+0.002) | step 50 (-0.045) |
| i5_s1 | 0.606 / 0.605 / 0.534 / 0.483 / 0.481 | step 50 (-0.123) | step 100 (-0.124) | step 100 (-0.124) |
| i5cons_consfib_s0 | 0.606 / 0.632 / 0.632 / 0.645 / 0.614 | step 50 (+0.040) | step 50 (+0.040) | step 10 (+0.026) |
| i5cons_consspec_s0 | 0.606 / 0.606 / 0.606 / 0.632 / 0.629 | step 50 (+0.027) | step 10 (+0.000) | step 100 (+0.023) |
| i5cons_consspec_s1 | 0.606 / 0.634 / 0.631 / 0.638 / 0.644 | step 100 (+0.038) | step 100 (+0.038) | step 100 (+0.038) |
| i5cons_null_s0 | 0.606 / 0.590 / 0.547 / 0.524 / 0.502 | step 10 (-0.016) | step 0 (+0.000) | step 10 (-0.016) |
| i5cons_s0 | 0.606 / 0.589 / 0.588 / 0.635 / 0.606 | step 50 (+0.029) | step 10 (-0.016) | step 50 (+0.029) |
| i5cons_s1 | 0.606 / 0.628 / 0.595 / 0.578 / 0.614 | step 10 (+0.023) | step 10 (+0.023) | step 10 (+0.023) |
| i5cons_s2 | 0.606 / 0.563 / 0.596 / 0.599 / 0.642 | step 10 (-0.043) | step 0 (+0.000) | step 100 (+0.036) |
| i5cons_s3 | 0.606 / 0.592 / 0.609 / 0.611 / 0.650 | step 100 (+0.044) | step 0 (+0.000) | step 10 (-0.014) |
| pl_i5w_s0 | 0.606 / 0.512 / 0.454 / 0.463 / 0.467 | step 50 (-0.143) | step 100 (-0.139) | step 50 (-0.143) |
| pl_i5w_s1 | 0.606 / 0.414 / 0.391 / 0.408 / 0.406 | step 100 (-0.200) | step 100 (-0.200) | step 50 (-0.197) |
| pl_i5wcons_s0 | 0.606 / 0.622 / 0.613 / 0.627 / 0.625 | step 100 (+0.019) | step 10 (+0.017) | step 50 (+0.021) |
| pl_i5wcons_s1 | 0.606 / 0.589 / 0.607 / 0.606 / 0.625 | step 0 (+0.000) | step 0 (+0.000) | step 50 (-0.000) |
| pl_s0 | 0.606 / 0.634 / 0.651 / 0.672 / 0.677 | step 100 (+0.071) | step 100 (+0.071) | step 100 (+0.071) |
| pl_s1 | 0.606 / 0.638 / 0.654 / 0.677 / 0.640 | step 25 (+0.048) | step 25 (+0.048) | step 100 (+0.034) |
| pl_spec_s0 | 0.606 / 0.619 / 0.595 / 0.594 / 0.591 | step 25 (-0.011) | step 25 (-0.011) | step 100 (-0.015) |
| pl_spec_s1 | 0.606 / 0.461 / 0.435 / 0.476 / 0.459 | step 0 (+0.000) | step 0 (+0.000) | step 25 (-0.171) |
| pl_tv_s0 | 0.606 / 0.401 / 0.412 / 0.425 / 0.412 | step 0 (+0.000) | step 0 (+0.000) | step 0 (+0.000) |
| pl_tv_s1 | 0.606 / 0.403 / 0.408 / 0.417 / 0.409 | step 0 (+0.000) | step 0 (+0.000) | step 0 (+0.000) |
| spec_only_s0 | 0.606 / 0.602 / 0.609 / 0.645 / 0.641 | step 25 (+0.004) | step 10 (-0.004) | step 100 (+0.035) |
| spec_only_s1 | 0.606 / 0.628 / 0.599 / 0.630 / 0.653 | step 10 (+0.022) | step 10 (+0.022) | step 100 (+0.047) |

Idea 5 gradient + coarse agreement (4): fixed step 100 +0.022; best possible +0.033; picked by Idea 5 +0.013; picked by Idea 5 control, ImageNet backbone +0.002; picked by current scorer +0.019
Idea 5 gradient alone (2): fixed step 100 -0.079; best possible +0.001; picked by Idea 5 -0.084; picked by Idea 5 control, ImageNet backbone -0.061; picked by current scorer -0.085
pseudo-labels (10): fixed step 100 -0.075; best possible +0.020; picked by Idea 5 -0.022; picked by Idea 5 control, ImageNet backbone -0.021; picked by current scorer -0.040
scrambled-input control (1): fixed step 100 -0.103; best possible +0.000; picked by Idea 5 -0.016; picked by Idea 5 control, ImageNet backbone +0.000; picked by current scorer -0.016
