fonts with real Greek and Latin capitals: 45
glyph bank (1440, 128, 128), Latin-only share 0.22, held-out fonts 9
held-out fonts: AUROC Latin-only vs Greek 0.865; mean p_latin on Greek 0.33, on Latin-only 0.67
real handwritten Greek letters (HomerComp held-out, same degradation): mean p_latin 0.35, share called Latin-only (p > 0.5) 0.29

| map (3 cm Scroll 1 region) | letter share | Greek evidence | Latin-only evidence | Latin-only as share of the two |
|---|---|---|---|---|
| standard Scroll 1 model | 0.803 | 0.610 | 0.193 | 0.240 |
| weak model before adaptation | 0.646 | 0.489 | 0.157 | 0.242 |
| after 100 steps: Idea 5 gradient, seed 0 | 0.686 | 0.574 | 0.113 | 0.164 |
| after 100 steps: Idea 5 gradient, seed 1 | 0.729 | 0.571 | 0.158 | 0.217 |
| after 100 steps: Idea 5 gradient, seed 2 | 0.691 | 0.540 | 0.151 | 0.219 |
| after 100 steps: Idea 5 gradient, seed 3 (collapsed) | 0.589 | 0.485 | 0.104 | 0.177 |
| after 100 steps: real labels | 0.713 | 0.524 | 0.189 | 0.265 |
| after 100 steps: pseudo-labels | 0.637 | 0.522 | 0.115 | 0.180 |
| after 100 steps: earlier scorer gradient (streaks) | 0.613 | 0.507 | 0.107 | 0.174 |
| after 100 steps: entropy loss (collapsed) | 0.441 | 0.401 | 0.041 | 0.092 |
| standard model, 32 px blocks shuffled | 0.070 | 0.052 | 0.019 | 0.268 |
