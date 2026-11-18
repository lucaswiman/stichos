## Cleaner v2: held-out papyrus pages
| level | Dice cleaned vs clean | Dice input vs clean |
|---|---|---|
| 0 | 0.802 | 0.761 |
| 0.4 | 0.763 | 0.671 |
| 0.8 | 0.712 | 0.609 |
| 1.2 | 0.633 | 0.570 |
| 1.6 | 0.615 | 0.576 |
| 2.0 | 0.585 | 0.566 |

## Frame scores (v2) on the benchmark
| scorer | Scroll 1 all maps: map / frame | E4 sweep: map, knobs | E5: frames preferring unscaled (labels 43/48) | other scrolls sweep (E6): map / frame, knobs | checkpoint ladder (L3): map / frame | half-scale preferred, of 48 (labels 17) |
|---|---|---|---|---|---|---|
| idea4v2_D1 | 0.863 / 0.796 | 0.787, 4/5 | 28 | 0.742 / 0.615, 0/5 | 0.432 / 0.362 | 48 |
| idea4v2_D2 | 0.841 / 0.757 | 0.759, 4/5 | 11 | 0.733 / 0.614, 0/5 | 0.432 / 0.361 | 48 |
| idea4v2_D3 | 0.577 / 0.554 | 0.442, 2/5 | 19 | 0.272 / 0.393, 2/5 | 0.568 / 0.593 | 2 |
| idea4v2_D4 | 0.831 / 0.721 | 0.755, 4/5 | 15 | 0.728 / 0.617, 0/5 | 0.432 / 0.411 | 48 |
| idea4v2_D5 | 0.800 / 0.771 | 0.691, 3/5 | 10 | 0.696 / 0.592, 0/5 | 0.568 / 0.463 | 47 |
| idea4v2_D6 | 0.849 / 0.771 | 0.767, 4/5 | 14 | 0.724 / 0.614, 0/5 | 0.432 / 0.362 | 48 |

## Idea 4b (v2): mean label AP over the 48 other-scroll frames; 'wins' = frames where the cleaned map has higher AP than the map
Control: 'blurred' = the map smoothed with a Gaussian of 3 px at the 192 px scale, to check that any gain is not just smoothing.
| map | map itself (P) | rank map (S) | blurred P | cleaned | cleaned x S | wins cleaned vs P | wins cleaned vs blurred P |
|---|---|---|---|---|---|---|---|
| base | 0.5916 | 0.5551 | 0.6066 | 0.5033 | 0.5493 | 5/48 | 2/48 |
| k1_s0.5 | 0.5197 | 0.4901 | 0.5194 | 0.5104 | 0.4950 | 17/48 | 19/48 |
| k7_tta | 0.6423 | 0.6019 | 0.6527 | 0.6118 | 0.6066 | 17/48 | 13/48 |
| l3_main_s80 | 0.4215 | 0.4131 | 0.4549 | 0.4435 | 0.4226 | 33/48 | 18/48 |
| l3_main_s200 | 0.4410 | 0.4260 | 0.4775 | 0.4586 | 0.4337 | 28/48 | 13/48 |
| l3_main_s450 | 0.4873 | 0.4638 | 0.5177 | 0.4752 | 0.4657 | 15/48 | 8/48 |
| l3_main_s1200 | 0.6010 | 0.5737 | 0.6242 | 0.5375 | 0.5734 | 10/48 | 3/48 |
| l3_half | 0.5637 | 0.5379 | 0.5882 | 0.5035 | 0.5379 | 9/48 | 3/48 |
| l3_noise25 | 0.6131 | 0.5861 | 0.6332 | 0.5469 | 0.5847 | 8/48 | 1/48 |
