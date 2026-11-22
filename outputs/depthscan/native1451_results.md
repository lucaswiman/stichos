# PHerc. 1451 native Hecate pilot

Each target row uses one preselected 0.966 cm² crop on the same 9.6 µm lattice. Native Hecate predictions were pooled 4×4 from the 2.4 µm grid. Each LetterSeg score averages original and left–right reflected views. The original-view score is also in the JSON.

High-pass correlations use a Gaussian subtraction of σ=40 pixels and the common valid interior. Each reduced-reader comparator cell gives matching and opposite depth-order correlations at the same center.

The mirror-invariant layout search peaked on t3h_00 at +24.0 µm, order down. Its score was +0.123 versus -0.006 in the paired order. It ranked 9/32 against the maxima from size-matched shuffled searches.

[Registered images for the highest-scoring setting](native1451_calibrated_peak.png) · [Complete layout calibration](ocr_search/native_summary.json)

## pherc0841

Coarse origin (y, x) (1568, 2848). Common valid area 0.966 cm². The mean CT intensity within ±45 µm peaks at -18.0 µm. Hecate order/depth combinations completed 6/6.

Positive-control gate passes. Evaluated 800,517 validation pixels, including 180,771 ink pixels. Hecate's training overlap with this reference is unknown.

The cached Argus reference is the same crop. Its nominal 0 µm condition uses planes −8 through +7, with a physical midpoint of −4.8 µm.

| Nominal center (µm) | Order | Model | Ink share | LetterSeg A / B | AUC | AP |
| --- | --- | --- | --- | --- | --- | --- |
| +0.0 | up | Hecate 2.4 | 0.147 | +0.121 / +0.112 | 0.922 | 0.780 |
| +0.0 | up | argus | 0.264 | +0.168 / +0.179 | 0.883 | 0.749 |
| +0.0 | down | Hecate 2.4 | 0.035 | +0.068 / +0.059 | 0.660 | 0.404 |
| +0.0 | down | argus | 0.192 | +0.014 / -0.004 | 0.552 | 0.250 |
| +28.8 | up | Hecate 2.4 | 0.139 | +0.166 / +0.110 | 0.864 | 0.654 |
| +28.8 | down | Hecate 2.4 | 0.044 | +0.069 / +0.041 | 0.709 | 0.427 |
| -28.8 | up | Hecate 2.4 | 0.169 | +0.162 / +0.129 | 0.866 | 0.703 |
| -28.8 | down | Hecate 2.4 | 0.047 | +0.106 / +0.125 | 0.640 | 0.364 |

## w1451_11

Coarse origin (y, x) (2592, 1696). Common valid area 0.966 cm². The mean CT intensity within ±45 µm peaks at -6.0 µm. Hecate order/depth combinations completed 6/6.

| Center (µm) | Order | Model | Ink share | LetterSeg A / B | r vs Hecate reverse | r vs Argus | r vs Tequila | r vs Ink9um |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| +4.8 | up | Hecate 2.4 | 0.147 | +0.032 / +0.043 | +0.059 | +0.146 / +0.055 | +0.045 / +0.094 | +0.089 / +0.044 |
| +4.8 | up | argus | 0.390 | -0.098 / -0.057 | — | — / — | — / — | — / — |
| +4.8 | up | tequila | 0.650 | +0.014 / +0.014 | — | — / — | — / — | — / — |
| +4.8 | up | ink9um | 0.523 | -0.011 / -0.067 | — | — / — | — / — | — / — |
| +4.8 | down | Hecate 2.4 | 0.093 | +0.052 / +0.032 | +0.059 | +0.058 / -0.014 | +0.050 / +0.021 | +0.088 / -0.032 |
| +4.8 | down | argus | 0.515 | -0.061 / -0.079 | — | — / — | — / — | — / — |
| +4.8 | down | tequila | 0.565 | +0.031 / +0.043 | — | — / — | — / — | — / — |
| +4.8 | down | ink9um | 0.446 | -0.127 / -0.123 | — | — / — | — / — | — / — |
| -24.0 | up | Hecate 2.4 | 0.100 | +0.034 / +0.038 | -0.036 | +0.150 / -0.038 | +0.081 / +0.001 | +0.078 / +0.020 |
| -24.0 | up | argus | 0.329 | -0.161 / -0.111 | — | — / — | — / — | — / — |
| -24.0 | up | tequila | 0.618 | +0.047 / +0.005 | — | — / — | — / — | — / — |
| -24.0 | up | ink9um | 0.471 | +0.023 / -0.020 | — | — / — | — / — | — / — |
| -24.0 | down | Hecate 2.4 | 0.095 | -0.016 / -0.004 | -0.036 | +0.152 / -0.013 | +0.077 / +0.014 | +0.099 / -0.034 |
| -24.0 | down | argus | 0.472 | -0.089 / -0.144 | — | — / — | — / — | — / — |
| -24.0 | down | tequila | 0.562 | -0.081 / -0.084 | — | — / — | — / — | — / — |
| -24.0 | down | ink9um | 0.436 | +0.023 / -0.029 | — | — / — | — / — | — / — |
| +33.6 | up | Hecate 2.4 | 0.128 | -0.115 / -0.079 | -0.024 | +0.169 / +0.033 | +0.164 / +0.018 | +0.097 / -0.000 |
| +33.6 | up | argus | 0.398 | -0.090 / -0.083 | — | — / — | — / — | — / — |
| +33.6 | up | tequila | 0.639 | -0.071 / -0.018 | — | — / — | — / — | — / — |
| +33.6 | up | ink9um | 0.558 | -0.005 / +0.009 | — | — / — | — / — | — / — |
| +33.6 | down | Hecate 2.4 | 0.064 | +0.077 / +0.090 | -0.024 | +0.102 / -0.064 | +0.062 / +0.061 | +0.009 / -0.022 |
| +33.6 | down | argus | 0.462 | +0.035 / +0.055 | — | — / — | — / — | — / — |
| +33.6 | down | tequila | 0.551 | +0.092 / +0.052 | — | — / — | — / — | — / — |
| +33.6 | down | ink9um | 0.440 | -0.097 / -0.098 | — | — / — | — / — | — / — |

## t3h_00

Coarse origin (y, x) (2976, 1312). Common valid area 0.966 cm². The mean CT intensity within ±45 µm peaks at +8.4 µm. Hecate order/depth combinations completed 6/6.

| Center (µm) | Order | Model | Ink share | LetterSeg A / B | r vs Hecate reverse | r vs Argus | r vs Tequila | r vs Ink9um |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -4.8 | up | Hecate 2.4 | 0.010 | +0.016 / +0.078 | +0.046 | +0.035 / -0.033 | -0.016 / -0.055 | -0.049 / +0.034 |
| -4.8 | up | argus | 0.057 | -0.059 / -0.087 | — | — / — | — / — | — / — |
| -4.8 | up | tequila | 0.118 | -0.109 / -0.082 | — | — / — | — / — | — / — |
| -4.8 | up | ink9um | 0.096 | -0.020 / -0.010 | — | — / — | — / — | — / — |
| -4.8 | down | Hecate 2.4 | 0.042 | +0.095 / +0.104 | +0.046 | +0.092 / +0.029 | +0.116 / -0.020 | +0.051 / +0.026 |
| -4.8 | down | argus | 0.131 | -0.130 / -0.110 | — | — / — | — / — | — / — |
| -4.8 | down | tequila | 0.191 | +0.059 / +0.043 | — | — / — | — / — | — / — |
| -4.8 | down | ink9um | 0.138 | -0.057 / -0.018 | — | — / — | — / — | — / — |
| -33.6 | up | Hecate 2.4 | 0.014 | +0.038 / +0.077 | +0.008 | +0.106 / +0.011 | -0.014 / +0.025 | +0.082 / +0.008 |
| -33.6 | up | argus | 0.052 | -0.043 / -0.056 | — | — / — | — / — | — / — |
| -33.6 | up | tequila | 0.123 | +0.028 / +0.043 | — | — / — | — / — | — / — |
| -33.6 | up | ink9um | 0.077 | +0.074 / +0.037 | — | — / — | — / — | — / — |
| -33.6 | down | Hecate 2.4 | 0.048 | +0.081 / +0.128 | +0.008 | +0.175 / -0.047 | +0.086 / +0.002 | +0.081 / +0.024 |
| -33.6 | down | argus | 0.136 | +0.010 / +0.017 | — | — / — | — / — | — / — |
| -33.6 | down | tequila | 0.134 | -0.003 / -0.006 | — | — / — | — / — | — / — |
| -33.6 | down | ink9um | 0.130 | +0.075 / +0.067 | — | — / — | — / — | — / — |
| +24.0 | up | Hecate 2.4 | 0.012 | -0.021 / -0.027 | -0.003 | +0.190 / -0.007 | +0.073 / -0.009 | +0.062 / +0.034 |
| +24.0 | up | argus | 0.072 | -0.002 / -0.006 | — | — / — | — / — | — / — |
| +24.0 | up | tequila | 0.129 | +0.008 / +0.019 | — | — / — | — / — | — / — |
| +24.0 | up | ink9um | 0.051 | +0.085 / +0.049 | — | — / — | — / — | — / — |
| +24.0 | down | Hecate 2.4 | 0.023 | +0.130 / +0.083 | -0.003 | +0.068 / -0.040 | +0.072 / +0.046 | +0.066 / +0.075 |
| +24.0 | down | argus | 0.120 | -0.074 / -0.079 | — | — / — | — / — | — / — |
| +24.0 | down | tequila | 0.146 | +0.012 / +0.044 | — | — / — | — / — | — / — |
| +24.0 | down | ink9um | 0.100 | -0.066 / -0.027 | — | — / — | — / — | — / — |

## t3yb_12

Coarse origin (y, x) (928, 2080). Common valid area 0.966 cm². The mean CT intensity within ±45 µm peaks at -1.2 µm. Hecate order/depth combinations completed 6/6.

| Center (µm) | Order | Model | Ink share | LetterSeg A / B | r vs Hecate reverse | r vs Argus | r vs Tequila | r vs Ink9um |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -4.8 | up | Hecate 2.4 | 0.023 | -0.043 / -0.173 | +0.025 | +0.131 / +0.065 | +0.080 / +0.023 | +0.024 / +0.067 |
| -4.8 | up | argus | 0.056 | -0.135 / -0.160 | — | — / — | — / — | — / — |
| -4.8 | up | tequila | 0.117 | -0.011 / -0.021 | — | — / — | — / — | — / — |
| -4.8 | up | ink9um | 0.095 | -0.097 / -0.129 | — | — / — | — / — | — / — |
| -4.8 | down | Hecate 2.4 | 0.026 | -0.050 / -0.012 | +0.025 | +0.076 / +0.026 | +0.095 / +0.043 | +0.077 / -0.047 |
| -4.8 | down | argus | 0.060 | +0.044 / -0.006 | — | — / — | — / — | — / — |
| -4.8 | down | tequila | 0.121 | -0.080 / -0.061 | — | — / — | — / — | — / — |
| -4.8 | down | ink9um | 0.053 | -0.075 / -0.116 | — | — / — | — / — | — / — |
| -33.6 | up | Hecate 2.4 | 0.011 | +0.053 / -0.030 | +0.017 | +0.066 / -0.012 | +0.035 / +0.052 | -0.035 / +0.091 |
| -33.6 | up | argus | 0.028 | -0.047 / -0.047 | — | — / — | — / — | — / — |
| -33.6 | up | tequila | 0.080 | -0.043 / -0.062 | — | — / — | — / — | — / — |
| -33.6 | up | ink9um | 0.066 | -0.051 / -0.089 | — | — / — | — / — | — / — |
| -33.6 | down | Hecate 2.4 | 0.033 | +0.021 / +0.040 | +0.017 | +0.122 / +0.025 | +0.119 / +0.046 | +0.083 / +0.001 |
| -33.6 | down | argus | 0.025 | -0.036 / -0.004 | — | — / — | — / — | — / — |
| -33.6 | down | tequila | 0.109 | -0.103 / -0.085 | — | — / — | — / — | — / — |
| -33.6 | down | ink9um | 0.052 | +0.028 / +0.023 | — | — / — | — / — | — / — |
| +24.0 | up | Hecate 2.4 | 0.013 | +0.039 / +0.025 | +0.007 | +0.105 / -0.036 | +0.091 / -0.016 | +0.041 / -0.018 |
| +24.0 | up | argus | 0.068 | -0.088 / -0.033 | — | — / — | — / — | — / — |
| +24.0 | up | tequila | 0.127 | -0.094 / -0.048 | — | — / — | — / — | — / — |
| +24.0 | up | ink9um | 0.086 | -0.063 / -0.055 | — | — / — | — / — | — / — |
| +24.0 | down | Hecate 2.4 | 0.021 | +0.059 / +0.010 | +0.007 | +0.092 / -0.011 | +0.049 / +0.042 | -0.002 / -0.032 |
| +24.0 | down | argus | 0.077 | -0.025 / -0.062 | — | — / — | — / — | — / — |
| +24.0 | down | tequila | 0.115 | -0.003 / -0.007 | — | — / — | — / — | — / — |
| +24.0 | down | ink9um | 0.063 | -0.035 / +0.005 | — | — / — | — / — | — / — |

