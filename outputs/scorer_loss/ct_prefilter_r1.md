## Scroll 1 region 1: weak model run on filtered CT (no retraining)
| CT filter | CT variance removed | label AP left / right | same after a 0.15 mm blur of the map | map variance at 40-67 um | correlation with the unfiltered map |
|---|---|---|---|---|---|
| none | 0.0% | 0.727 / 0.652 | 0.777 / 0.705 | 0.524% | 1.000 |
| ridge | 2.0% | 0.710 / 0.623 | 0.762 / 0.678 | 0.514% | 0.978 |
| ridge0 | 9.7% | 0.683 / 0.570 | 0.733 / 0.625 | 0.568% | 0.916 |
| ridge45 | 2.7% | 0.711 / 0.600 | 0.759 / 0.647 | 0.549% | 0.964 |
| low2 | 14.4% | 0.517 / 0.386 | 0.585 / 0.407 | 0.304% | 0.743 |
| low5 | 35.3% | 0.275 / 0.256 | 0.280 / 0.252 | 0.090% | 0.360 |
