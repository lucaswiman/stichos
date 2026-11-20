PHerc. 1447 w058 + w060, inside the certainty mask; 136 cells of 256 px with labels; label stroke width 65 / 62 px. Difference to the raw argus map, 90% interval from a block bootstrap over cells.

| Map | AUC | AP | AUC minus raw argus (90% interval) | AP minus raw argus (90% interval) | share of resamples with AUC above raw |
|---|---|---|---|---|---|
| argus, raw | 0.810 | 0.670 |  |
| argus, traceA | 0.836 | 0.695 | +0.026 (+0.009 to +0.042) | +0.025 (+0.010 to +0.040) | 99% |
| argus, traceB | 0.830 | 0.684 | +0.020 (+0.003 to +0.036) | +0.014 (-0.001 to +0.029) | 98% |
| argus, redrawn, threshold 0.3 | 0.708 | 0.389 | -0.102 (-0.116 to -0.089) | -0.280 (-0.312 to -0.249) | 0% |
| argus, redrawn, threshold 0.5 | 0.725 | 0.450 | -0.086 (-0.097 to -0.075) | -0.220 (-0.242 to -0.198) | 0% |
| argus, redrawn, threshold 0.7 | 0.721 | 0.479 | -0.090 (-0.105 to -0.077) | -0.190 (-0.207 to -0.174) | 0% |
| argus, redrawn after blur 8 px, threshold 0.3 | 0.713 | 0.430 | -0.098 (-0.111 to -0.085) | -0.240 (-0.269 to -0.213) | 0% |
| argus, redrawn after blur 8 px, threshold 0.5 | 0.709 | 0.471 | -0.101 (-0.118 to -0.088) | -0.198 (-0.219 to -0.182) | 0% |
