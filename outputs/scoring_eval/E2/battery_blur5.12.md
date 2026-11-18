## D2 (arm a, OOF fold models) E1 battery, blur 5.12; 120 frames; logit SD 3.461; identity AUROC 0.949

| transform | median abs d / SD | mean d (pos) | AUROC |
|---|---|---|---|
| identity | 0.000 | +0.000 | 0.949 |
| hflip | 0.000 | +0.000 | 0.949 |
| vflip | 0.000 | +0.000 | 0.949 |
| rot90 | 0.000 | -0.000 | 0.949 |
| rot180 | 0.000 | +0.000 | 0.949 |
| transpose | 0.000 | +0.000 | 0.949 |
| rot17 | 0.133 | -0.663 | 0.949 |
| gamma0.5 | 0.055 | +0.282 | 0.949 |
| gamma2 | 0.085 | -0.445 | 0.948 |
| sigmoid12 | 0.033 | +0.225 | 0.955 |
| scale0.5 | 0.000 | +0.000 | 0.949 |
| unsharp | 0.027 | +0.155 | 0.953 |
| hard0.5 | 0.044 | +0.250 | 0.957 |
| erode1 | 0.117 | -0.877 | 0.944 |
| dilate1 | 0.152 | +0.959 | 0.955 |
| alpha0.25 | 0.029 | -0.092 | 0.943 |
| alpha0.5 | 0.448 | -3.492 | 0.749 |
| alpha0.75 | 0.612 | -4.886 | 0.639 |
| alpha1 | 0.603 | -4.858 | 0.644 |
| blur3 | 0.066 | -0.427 | 0.942 |
| blur6 | 0.228 | -1.866 | 0.907 |
| blur13 | 0.565 | -5.013 | 0.641 |
| noise0.1 | 0.142 | -0.832 | 0.934 |
| noise0.2 | 0.306 | -2.540 | 0.872 |
| noise0.4 | 0.480 | -4.489 | 0.736 |
| drop0.25 | 0.079 | -0.910 | 0.921 |
| drop0.5 | 0.300 | -2.860 | 0.812 |

- alpha means (pos): [2.832, 2.74, -0.66, -2.054, -2.026]; frames monotone non-increasing: 20%
- alpha 0 vs .25: wins 43 losses 17 ties 0 p=0.000533
- alpha 0 vs .5: wins 52 losses 8
- blur 0/3/6/13 mean logit (pos): [2.832, 2.404, 0.965, -2.181] monotone=True
- noise 0/.1/.2/.4 mean logit (pos): [2.832, 2.0, 0.292, -1.657] monotone=True
- drop 0/.25/.5 mean logit (pos): [2.832, 1.922, -0.028] monotone=True
- alpha .25 effect (pos) -0.092; quarter = 0.023