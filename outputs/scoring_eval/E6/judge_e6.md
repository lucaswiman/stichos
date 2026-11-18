### E6 blind Fable pair judge (48 pairs, 2 judges x 24; ratings in outputs/fable_labels/pairs_E6.csv)

Agreement is with per-frame label AP on the same frame. 10 of 48 calls were coin flips, 6 were "clearly"; the judge chose left in 22 of 48 (no side lean this time).

| pair (A vs B) | mean AP A / B | judge prefers A | labels prefer A | D2 blur 0 prefers A | judge agrees with labels (all; abs dAP >= 0.03) | D2 agrees with labels (all; >= 0.03) |
|---|---|---|---|---|---|---|
| base vs k1_s0.84 | 0.589 / 0.596 | 5/16 | 7/16 | 1/16 | 12/16; 11/15 | 10/16; 9/15 |
| base vs k1_s0.5 | 0.589 / 0.519 | 8/16 | 9/16 | 0/16 | 11/16; 11/15 | 7/16; 6/15 |
| base vs k2_d0.75 | 0.589 / 0.584 | 8/16 | 5/16 | 8/16 | 11/16; 4/8 | 9/16; 5/8 |
| all | | 21/48 | 21/48 | 9/48 | 34/48; 26/38 | 26/48; 20/38 |

Notes.
- In this low-legibility test bed the blind judge agrees with labels more often than D2 does (34/48 vs 26/48), the reverse of the near-tie on Scroll 1 (E4: 32/46 vs 33/46).
- D2's miss on in-plane scale is a systematic bias, not noise: it prefers the downscaled (smoother) map in 16/16 frames at scale 0.5 and 15/16 at scale 0.84. The judge does not share it (8/16 and 11/16), and its notes describe the smooth half as "oversized shapeless blobs or smears".
- Per-frame label AP here rests on a few sparsely painted letters per frame, so single-frame truth is itself noisy; the table should be read at the level of the totals.
