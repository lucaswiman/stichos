## Scroll 1 region 2: weak model run on filtered CT (no retraining)
| CT filter | CT variance removed | label AP left / right | same after a 0.15 mm blur of the map | map variance at 40-67 um | correlation with the unfiltered map |
|---|---|---|---|---|---|
| none | 0.0% | 0.744 / 0.612 | 0.804 / 0.664 | 0.699% | 1.000 |
| ridge | 1.4% | 0.737 / 0.609 | 0.795 / 0.657 | 0.675% | 0.979 |
| ridge0 | 8.3% | 0.704 / 0.585 | 0.760 / 0.625 | 0.725% | 0.904 |
| ridge45 | 2.8% | 0.746 / 0.579 | 0.808 / 0.629 | 0.740% | 0.953 |
| low2 | 13.3% | 0.548 / 0.458 | 0.626 / 0.497 | 0.342% | 0.748 |
| low5 | 33.4% | 0.336 / 0.307 | 0.349 / 0.321 | 0.095% | 0.406 |
