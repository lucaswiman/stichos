# PHerc. 1451 frozen detector map checks

All 54 maps matched their expected encoding, shape, and valid domain. The comparison used 128-pixel Tequila and Ink9um tiles and cached 256-pixel Argus tiles.

| Surface | Detector | Mean map probability range | Pixel share above 0.5 |
|---|---|---:|---:|
| w1451_11 | argus | 0.487–0.524 | 0.434–0.528 |
| w1451_11 | tequila | 0.511–0.537 | 0.512–0.597 |
| w1451_11 | ink9um | 0.450–0.476 | 0.340–0.415 |
| t3h_00 | argus | 0.313–0.344 | 0.116–0.178 |
| t3h_00 | tequila | 0.394–0.401 | 0.153–0.177 |
| t3h_00 | ink9um | 0.329–0.343 | 0.079–0.102 |
| t3yb_12 | argus | 0.298–0.325 | 0.096–0.132 |
| t3yb_12 | tequila | 0.387–0.397 | 0.141–0.159 |
| t3yb_12 | ink9um | 0.335–0.344 | 0.086–0.104 |

## Stroke-scale correlation in 1024-pixel frames

Ranges span the three depths and both orders for each surface. Each entry is a range of equal-frame means. The JSON includes each frame and the 1536-pixel comparison.

| Surface | Detector pair | Registered | Shifted 128 px | Second detector reversed |
|---|---|---:|---:|---:|
| w1451_11 | argus / tequila | 0.346–0.386 | -0.021–-0.006 | 0.020–0.072 |
| w1451_11 | argus / ink9um | 0.257–0.315 | -0.025–-0.007 | 0.019–0.048 |
| w1451_11 | tequila / ink9um | 0.222–0.261 | -0.008–0.001 | 0.060–0.094 |
| t3h_00 | argus / tequila | 0.327–0.454 | -0.006–0.018 | 0.028–0.104 |
| t3h_00 | argus / ink9um | 0.233–0.312 | -0.016–0.011 | 0.017–0.027 |
| t3h_00 | tequila / ink9um | 0.252–0.340 | -0.001–0.011 | 0.059–0.110 |
| t3yb_12 | argus / tequila | 0.350–0.426 | -0.011–0.019 | 0.056–0.109 |
| t3yb_12 | argus / ink9um | 0.224–0.282 | -0.004–0.009 | 0.037–0.084 |
| t3yb_12 | tequila / ink9um | 0.259–0.307 | 0.001–0.021 | 0.069–0.125 |

## PHerc0841 registered positive control

| Detector pair | 1024-pixel frames | Registered | Shifted 128 px |
|---|---:|---:|---:|
| fine_argus_up / native_tequila | 10 | 0.353 | -0.004 |
| fine_argus_up / native_ink9um | 10 | 0.339 | -0.009 |
| fine_argus_down / native_tequila | 10 | 0.041 | 0.025 |
| fine_argus_down / native_ink9um | 10 | 0.020 | 0.014 |
| native_tequila / native_ink9um | 10 | 0.420 | -0.001 |

The PHerc. 1451 maps use one acquisition. Registration of strokes or scan texture may raise the correlations. The PHerc0841 cross-acquisition comparison used the fine Argus map and two native-scan maps.
