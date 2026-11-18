## D2 (arm a, OOF fold models) E1 battery, blur 0.0; 120 frames; logit SD 7.571; identity AUROC 0.983

| transform | median abs d / SD | mean d (pos) | AUROC |
|---|---|---|---|
| identity | 0.000 | +0.000 | 0.983 |
| hflip | 0.000 | +0.000 | 0.983 |
| vflip | 0.000 | +0.000 | 0.983 |
| rot90 | 0.000 | +0.000 | 0.983 |
| rot180 | 0.000 | +0.000 | 0.983 |
| transpose | 0.000 | +0.000 | 0.983 |
| rot17 | 0.078 | -1.355 | 0.982 |
| gamma0.5 | 0.045 | +0.535 | 0.983 |
| gamma2 | 0.071 | -0.865 | 0.980 |
| sigmoid12 | 0.701 | +6.710 | 0.984 |
| scale0.5 | 0.000 | +0.000 | 0.983 |
| unsharp | 0.097 | +0.153 | 0.963 |
| hard0.5 | 0.583 | -14.023 | 0.397 |
| erode1 | 0.170 | -2.821 | 0.979 |
| dilate1 | 0.183 | +1.322 | 0.981 |
| alpha0.25 | 0.000 | +0.270 | 0.981 |
| alpha0.5 | 0.347 | -9.866 | 0.776 |
| alpha0.75 | 0.478 | -8.666 | 0.843 |
| alpha1 | 0.478 | -8.893 | 0.829 |
| blur3 | 0.259 | -6.475 | 0.973 |
| blur6 | 0.315 | -8.154 | 0.942 |
| blur13 | 0.507 | -12.493 | 0.675 |
| noise0.1 | 0.199 | -4.815 | 0.946 |
| noise0.2 | 0.377 | -9.127 | 0.934 |
| noise0.4 | 0.611 | -13.204 | 0.778 |
| drop0.25 | 0.082 | -2.709 | 0.942 |
| drop0.5 | 0.304 | -7.698 | 0.852 |

- alpha means (pos): [10.517, 10.786, 0.651, 1.851, 1.624]; frames monotone non-increasing: 13%
- alpha 0 vs .25: wins 1 losses 19 ties 40 p=1
- alpha 0 vs .5: wins 56 losses 4
- blur 0/3/6/13 mean logit (pos): [10.517, 4.041, 2.363, -1.976] monotone=True
- noise 0/.1/.2/.4 mean logit (pos): [10.517, 5.702, 1.389, -2.687] monotone=True
- drop 0/.25/.5 mean logit (pos): [10.517, 7.808, 2.818] monotone=True
- alpha .25 effect (pos) +0.270; quarter = 0.067