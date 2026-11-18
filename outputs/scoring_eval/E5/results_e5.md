# E5 label-free tuning results

Stage A (stride 256, D2 on all 64 frames): g* (D2 blur 0) = 0.5, g** (blur 5.12) = 0.3

## Gain curve (stride 256)
| gain | D2 blur0 (64 fr) | D2 blur5.12 | AP pooled | AP frame-mean (48 fr) | ink3d r |
|---|---|---|---|---|---|
| 0.3 | 6.972 | 1.805 | 0.8735 | 0.8358 | 0.5070 |
| 0.4 | 7.357 | 1.758 | 0.8803 | 0.8402 | 0.5152 |
| 0.5 | 7.490 | 1.639 | 0.8823 | 0.8413 | 0.5229 |
| 0.6 | 7.411 | 1.569 | 0.8819 | 0.8394 | 0.5276 |
| 0.8 | 6.825 | 1.496 | 0.8756 | 0.8293 | 0.5271 |
| 1.0 | 5.477 | 1.165 | 0.8659 | 0.8176 | 0.5219 |
| 1.25 | 3.488 | 0.645 | 0.8438 | 0.7957 | 0.5037 |
| 1.6 | -1.638 | -1.044 | 0.7481 | 0.7308 | 0.4284 |

Peaks: D2_0 at gain 0.5, D2_5.12 at 0.3, pooled AP at 0.5, frame-mean AP at 0.5, ink3d r at 0.6. D2_0 and pooled-AP peak at the same gain: True.

## Stride-128 configs, Stage C pick
Label-free pick (D2 blur0) = custom:gain=0.5,stride=128,scale=0.84; blur-5.12 pick = custom:gain=0.5,stride=128

| config | D2 blur0 | D2 blur5.12 | AP pooled | AP frame-mean | ink3d r | dAP_pooled vs base128 | dAP frame-mean vs base128 [block-bootstrap 95% CI] |
|---|---|---|---|---|---|---|---|
| base128 | 6.800 | 1.383 | 0.8979 | 0.8521 | 0.5321 | +0.0000 | +0.0000 [+0.0000,+0.0000] |
| custom:gain=0.5,stride=128 (pick5.12) | 8.723 | 1.884 | 0.9139 | 0.8659 | 0.5274 | +0.0160 | +0.0138 [+0.0066,+0.0256] |
| custom:gain=0.5,stride=128,scale=0.84 (PICK) | 9.139 | 1.718 | 0.9021 | 0.8453 | 0.5125 | +0.0042 | -0.0067 [-0.0173,+0.0050] |
| custom:gain=0.3,stride=128 | 7.921 | 1.852 | 0.9074 | 0.8583 | 0.5099 | +0.0095 | +0.0062 [-0.0050,+0.0224] |

**GATE (D2 blur0 pick = custom:gain=0.5,stride=128,scale=0.84): NEUTRAL** (pooled dAP +0.0042, frame-mean dAP -0.0067, CI [-0.0173,+0.0050])
Blur-5.12 pick = custom:gain=0.5,stride=128: pooled dAP +0.0160, frame-mean dAP +0.0138 CI [+0.0066,+0.0256]
Regret of the pick vs label-best stride-128 config (custom:gain=0.5,stride=128, pooled AP 0.9139): 0.0118
Label-best among ALL maps in E5 (any stride): custom:gain=0.5,stride=128 0.9139