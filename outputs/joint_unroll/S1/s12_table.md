| shift | label AP | 3D-ink r | sameness (Pearson with shift 0) | ink frac | D2 (94 px frame) | D2 (16 win of 64 px) | B2 (16 win) | T10 (frame) |
|---|---|---|---|---|---|---|---|---|
| -23 | 0.4791 | 0.3464 | 0.4276 | 0.106 | -3.41 | -2.47 | 0.298 | 0.046 |
| -12 | 0.8225 | 0.5651 | 0.8326 | 0.183 | -0.60 | -0.82 | 0.455 | 0.042 |
| +0 | 0.8844 | 0.5659 | 1.0000 | 0.205 | -0.39 | -0.06 | 0.407 | 0.000 |
| +12 | 0.8475 | 0.5467 | 0.9216 | 0.189 | -0.81 | -0.24 | 0.427 | 0.047 |
| +24 | 0.8383 | 0.5230 | 0.9348 | 0.205 | -0.02 | 0.20 | 0.400 | 0.030 |

Loss vs shift 0 (AP, r): -23: +0.4053, +0.2196; -12: +0.0619, +0.0008; +12: +0.0369, +0.0193; +24: +0.0460, +0.0429  (half noise-20 unit: AP 0.01125, r 0.0145) -> responsive = True

Attention readout (slope of expected depth index vs shift, cells with >=5% baseline ink): {"512": {"n": 12, "median": -0.26864425975792994, "frac_le_m07": 0.0}, "256": {"n": 29, "median": -0.27808416800414065, "frac_le_m07": 0.0}}
Mean expected depth index per level: -23: 37.91 (peak w 0.045), -12: 39.43 (peak w 0.045), +0: 35.66 (peak w 0.043), +12: 30.32 (peak w 0.043), +24: 26.85 (peak w 0.046)
attention tracks physical depth (>=70% of 512 px cells slope <= -0.7): False
