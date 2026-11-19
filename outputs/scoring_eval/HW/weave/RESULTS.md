# Is the papyrus weave visible in ink maps, and can it be measured / removed?

Code: `code/scoring_eval/hw/weave/` (`weave_index.py` numpy index, `weave_torch.py` differentiable version, `notch.py` filter, `run_*.py`/`fig_spectra.py`/`q*_*.py` analyses).
Everything below uses only the data named in the brief. Figures: `spectra_all.png` (log power spectra, axes in cycles/mm, one panel per source), `spectra_profiles.png` (angular profile and axis-ridge contrast vs frequency), `crops_r1.png` (384 px crops, left to right: CT plane 8, CT plane 12, weak model, collapsed ent_s0 step 100, standard model). Raw numbers: `q1_table.json`, `q3_r1_rows.pkl`, `q3_o3.pkl`, `q4_*.pkl`, `q3a_tables.md`, `q4_tables.md`.

## Short answer
* The weave is directly visible in the CT spectrum as a "+" shaped ridge along the two frequency axes (`spectra_all.png`, first two panels). It is a broad ridge, not a line spectrum: there is no sharp fibre-pitch peak, just axis-aligned excess that is largest around 15-25 cycles/mm (period 40-65 um) and that stays 2-3x above the off-axis level out to Nyquist.
* Model maps carry a weaker version of the same "+" (ridge contrast 1.5-3x vs 3-6x in the CT) at the same orientations. They match the CT in orientation, but there is no phase coherence between CT and map at any scale (noise floor), so "the map paints the CT's actual fibres" is not shown; "the map has axis-aligned texture like the CT" is.
* The index W (below) separates collapsed/streaky/weak maps (W 0.07-0.20) from the good oracle map (0.05) and is a useful but modest quality signal inside one scroll's adaptation family (Spearman of -W with label AP +0.62 over the 53 checkpoints). It does NOT generalise as a general quality score: it is uncorrelated with AP across the 23 other-scroll sweep settings, rates the standard (strong) model as MORE weave-like than the weak model (0.10 vs 0.05), and is fooled by artefacts.
* Removing the weave by a Fourier notch changes label AP by at most +0.002 and never beats an energy-matched Gaussian blur. The weave carries only 0.03-0.9% of the map variance, so there is almost nothing to remove.

## 1. Is the weave there, and what is it?
Method: Hann-windowed 512 px tiles, step 256, power averaged over tiles (CT: all 16 planes averaged, and plane 8 alone; other-scroll maps: 16 frames per scroll). Orientation = peak of the angular profile of (power / ring-mean power) in the band 6-25 cycles/mm in 1 degree bins, searched within +-15 deg of 0 and 90. Angle 0 = energy on the fx axis = stripes varying along x = vertical fibres; 90 = fy axis = horizontal fibres. "Ridge contrast" = peak of the 3-bin smoothed angular profile / median profile. "Peak pitch" = frequency (searched 4-40 cycles/mm) of the maximum of (power within +-5 deg of the axes)/(off-axis power >= 15 deg), in 2 cycles/mm bins. "Nyquist ridge" = the same ratio in the last bin (about 50 cycles/mm).

| source | vertical-fibre axis, deg (contrast) | horizontal-fibre axis, deg (contrast) | frequency of max axis ridge (period), ratio | ridge ratio at Nyquist | W |
|---|---|---|---|---|---|
| R1 CT (mean of 16 planes) | 1.5 (2.8x) | 92.5 (5.3x) | 17 (59 um), 3.6x | 3.3x | 0.159 |
| R1 CT plane 8 | 1.5 (2.3x) | 92.5 (6.4x) | 17 (59 um), 3.7x | 3.2x | 0.163 |
| R1 standard model | 0.5 (2.1x) | 90.5 (3.0x) | 13 (77 um), 2.8x | 1.7x | 0.104 |
| R1 weak model (none) | 0.5 (1.7x) | 92.5 (1.7x) | 39 (26 um), 2.9x | 16.7x | 0.053 |
| R1 collapsed (ent_s0 step 100) | 0.5 (1.5x) | 91.5 (3.0x) | 39 (26 um), 3.5x | 127.9x | 0.076 |
| R1 oracle_s0 step 100 | 0.5 (1.7x) | 92.5 (1.6x) | 39 (26 um), 2.7x | 15.6x | 0.051 |
| R2 CT (mean of 16 planes) | 0.5 (2.6x) | 94.5 (3.9x) | 15 (67 um), 2.9x | 3.0x | 0.131 |
| R2 standard (canon) | 0.5 (1.9x) | 89.5 (2.5x) | 13 (77 um), 2.7x | 1.2x | 0.095 |
| R2 weak model (none) | -0.5 (1.6x) | 94.5 (1.5x) | 39 (26 um), 2.8x | 16.2x | 0.046 |
| E6 public model, scroll 0814 | 0.5 (2.0x) | 89.5 (1.6x) | 27 (37 um), 4.3x | 19.9x | 0.038 |
| E6 public model, scroll 0841 | -0.5 (1.9x) | 89.5 (1.5x) | 27 (37 um), 4.2x | 18.2x | 0.038 |
| E6 public model, scroll 0009B | -0.5 (1.5x) | 89.5 (1.6x) | 29 (34 um), 5.7x | 8.4x | 0.038 |
| early ladder main_s30, scroll 0814 | 0.5 (2.1x) | (100.5, 1.1x: none) | no clear peak (7: 143 um), 1.8x | 7.1x | 0.058 |
| early ladder main_s30, scroll 0841 | (-5.5, 2.1x) | (89.5, 0.9x: none) | no clear peak, 1.6x | 6.1x | 0.042 |
| early ladder main_s30, scroll 0009B | (5.5, 1.6x) | (90.5, 1.2x) | no clear peak, 1.5x | 2.1x | 0.037 |
| late ladder main_s1200, three scrolls | 0.5 / -5.5 / 0.5 (2.2 / 2.1 / 1.6x) | none (0.9-1.3x) | 26 um (noise) / 200 um | 7-17x | 0.039 / 0.031 / 0.045 |

Findings:
* **Orientation.** Fibre axes are the image axes to within a few degrees. Scroll 1 region 1 CT: vertical-fibre axis 1.5 deg, horizontal-fibre axis 92.5 deg (the horizontal ridge is about 2.5 deg off the image axis, visible as the tilted bar in the CT spectrum); region 2 CT: 0.5 deg and 94.5 deg. The CT is strongly dominated by horizontal fibres (ridge 4-6x vs 2.3-2.8x); `crops_r1.png` shows the horizontal streaks. Model maps put their vertical ridge at 0 +- 0.5 deg and the horizontal one at 89.5-94.5 deg; for other scrolls the vertical ridge (2x) is stronger than the horizontal one (1.5x), the reverse of the Scroll 1 CT. Orientation estimates from a single early-ladder map are unreliable (1.0x contrast, angles of -5.5/5.5/100 deg are noise); wedges of +-5 deg about 0/90 are used for the index.
* **Pitch.** There is no sharp pitch peak. In the Scroll 1 CT the axis ridge is broadest and strongest at 15-25 cycles/mm (about 40-65 um period; at the 9.6 um pixel this is 4-7 px), 3.6x the off-axis level, declining slowly to 2-3x at Nyquist. Model maps are low-passed (the standard model has essentially no power above ~13 cycles/mm, see the diamond-shaped spectrum) so the ridge peak found for them (13 cycles/mm = 77 um) is the edge of what the map contains, not a fibre pitch. Quoted pitch: weave ridge energy 40-65 um period, no single number.
* **CT versus map.** Magnitude-squared coherence between CT planes 2/6/10/14 and the maps (256 px tiles, 529 tiles, on the axis wedges, bands 0.02-0.5 cycles/px = 2-52 cycles/mm) is 0.002-0.02 (noise floor about 0.002) for the standard, weak and oracle maps, with one exception: collapsed ent_s0 against CT plane 2 at <10 cycles/mm (0.11 on the axes, 0.03 off-axis). Even CT plane 6 against CT plane 10 has only 0.01-0.025 on the axes, so fine-scale CT texture is not phase-stable across the 16 planes and the test has no power to show locking. Conclusion: same orientation, broadly the same fall-off, no demonstrated one-to-one correspondence of fibres.
* **Weave versus writing.** In the CT the "+" is present from 2 to 50 cycles/mm, i.e. including 6-25 cycles/mm (periods of 40-170 um), well below stroke width (0.7 mm = 1.4 cycles/mm) and letter height. In maps, text edges also load the axes, and in the standard model, which has no fine texture at all, text edges are the only source of axis-aligned power in the band (see failure cases).
* **Model grid artefacts, not weave.** The weak/oracle models have axis-aligned power at the very top of the spectrum (16x the off-axis level in the last bin; 128x in collapsed ent_s0) and the public model has a lattice of spots at about 28 cycles/mm on both axes and on the diagonals (visible in the E6/base panels; period 36 um = 4 px). These come from the network's stride/upsampling, not from the CT (CT Nyquist ridge 3x). The index band stops at 25 cycles/mm to keep them out, but E6/k6_nostride (stride removed) puts the lattice inside the band (W 0.63).

## 2. Weave index W (definition)
Input: a map P, pixel pitch p (um/px). Defaults: tile T = 512, step 256, band 6-25 cycles/mm, wedge half-width 5 deg, off-axis gap 15 deg, axes = image axes (0 and 90 deg, tilt 0).
1. For every full T x T tile: subtract the tile mean, multiply by a 2-D Hann window, S_t = |FFT2|^2. Pool S = sum_t S_t over tiles (energy pooled, so tiles with more fine-scale signal weigh more).
2. Frequency pixel f = (fx, fy) in cycles/px; r = |f|. Band B = {6 p/1000 <= r <= 25 p/1000} (6-25 cycles/mm; 0.058-0.24 cycles/px at 9.6 um).
3. d(f) = angular distance from f to the nearest axis (0 or 90 deg), in [0, 45]. Wedge A = B and d <= 5 deg (all four half-axes). Off region O = B and d >= 15 deg.
4. Ring-matched weights: for each integer ring k = round(r T) let nA(k), nO(k) be the number of A and O pixels. w(f) = +1 on A, w(f) = - nA(k)/nO(k) on O, 0 elsewhere. So sum w S = sum over rings of nA (mean_A S - mean_O S), the wedge power in excess of the isotropic off-axis level at the same radius.
5. **W = sum_f w(f) S(f) / sum_{f in B} S(f)** = share of band power that is axis-aligned excess. W = 0 for isotropic texture (white noise gives -0.0005), negative if the anisotropy is off-axis, 0.16 for the Scroll 1 CT. Companion `ridge_ratio` = mean_A S / mean_O S in the band (CT 2.2, standard 2.2, weak 1.5, collapsed 1.8).
It uses the map alone (no CT). If the axes are unknown, `estimate_tilt` scans tilt in -8..8 deg and takes the maximum (biased upward by the selection; it returned +1 to +3 deg for these maps, consistent with the CT's 1.5/92.5). Note W is a share of the band power, so it does not measure how much weave energy there is, and it is not defined when the band power is negligible (see failure cases). Frame-level values for 1024 px frames use the same definition with 9 tiles. For per-tile (1024 px) values, apply it to the tile.

## 3. Does it track quality?
### 3a. Tables (higher W = more weave; AP: label AP)
Region 1 and 2, each condition at step 100 (full table with the left/right-half indices and the share of power in the band, `q3a_tables.md`):

### Region 1 (step 100 unless stated; W_L/W_R = index on left (ADAPT) / right (HOLD) half; AP_L/AP_R from eval.json)

| map | W (full) | W_L | W_R | ridge ratio | band share of power | AP_L | AP_R |
|---|---|---|---|---|---|---|---|
| standard model | 0.1036 | 0.0940 | 0.1027 | 2.16 | 5.9e-04 | 0.888 | 0.925 |
| weak model before (none, step 0) | 0.0526 | 0.0577 | 0.0490 | 1.53 | 1.8e-02 | 0.726 | 0.652 |
| d2raw_s0 | 0.1987 | 0.2256 | 0.1820 | 3.64 | 1.4e-02 | 0.220 | 0.327 |
| d3_null_s0 | 0.0713 | 0.0772 | 0.0663 | 1.75 | 1.4e-02 | 0.319 | 0.279 |
| d3_s0 | 0.0673 | 0.0671 | 0.0678 | 1.70 | 8.4e-03 | 0.491 | 0.529 |
| d3_s1 | 0.0727 | 0.0802 | 0.0661 | 1.76 | 1.4e-02 | 0.366 | 0.465 |
| d3_s2 | 0.0802 | 0.0838 | 0.0764 | 1.86 | 6.5e-03 | 0.339 | 0.358 |
| d3_s3 | 0.0781 | 0.0856 | 0.0726 | 1.83 | 8.2e-03 | 0.424 | 0.376 |
| ent_s0 | 0.0762 | 0.0800 | 0.0720 | 1.79 | 4.9e-03 | 0.284 | 0.312 |
| i5_null_s0 | 0.0861 | 0.0934 | 0.0796 | 1.92 | 2.0e-02 | 0.472 | 0.339 |
| i5_s0 | 0.0620 | 0.0714 | 0.0533 | 1.63 | 1.6e-02 | 0.542 | 0.781 |
| i5_s0_cons | 0.0695 | 0.0798 | 0.0600 | 1.72 | 2.1e-02 | 0.757 | 0.679 |
| i5_s0_consR | 0.0811 | 0.0925 | 0.0696 | 1.86 | 2.2e-02 | 0.717 | 0.694 |
| i5_s0_img | 0.0577 | 0.0646 | 0.0509 | 1.58 | 2.1e-02 | 0.719 | 0.783 |
| i5_s0_rnd | 0.0727 | 0.0794 | 0.0675 | 1.76 | 1.3e-02 | 0.690 | 0.671 |
| i5_s1 | 0.0517 | 0.0546 | 0.0504 | 1.52 | 2.0e-02 | 0.693 | 0.826 |
| i5_s1_cons | 0.0558 | 0.0626 | 0.0501 | 1.56 | 2.2e-02 | 0.744 | 0.735 |
| i5_s1_consR | 0.0698 | 0.0802 | 0.0603 | 1.72 | 2.2e-02 | 0.736 | 0.710 |
| i5_s1_img | 0.0562 | 0.0637 | 0.0488 | 1.57 | 2.2e-02 | 0.691 | 0.623 |
| i5_s1_rnd | 0.0704 | 0.0786 | 0.0636 | 1.73 | 1.3e-02 | 0.702 | 0.695 |
| i5_s2 | 0.0549 | 0.0601 | 0.0486 | 1.55 | 1.6e-02 | 0.688 | 0.772 |
| i5_s2_cons | 0.0544 | 0.0608 | 0.0489 | 1.55 | 2.4e-02 | 0.726 | 0.680 |
| i5_s2_consR | 0.0659 | 0.0732 | 0.0579 | 1.68 | 2.1e-02 | 0.692 | 0.705 |
| i5_s3 | 0.0781 | 0.0860 | 0.0699 | 1.83 | 2.2e-02 | 0.281 | 0.282 |
| i5_s3_cons | 0.0489 | 0.0536 | 0.0446 | 1.49 | 2.3e-02 | 0.756 | 0.777 |
| i5_s3_consR | 0.0721 | 0.0838 | 0.0611 | 1.75 | 2.1e-02 | 0.728 | 0.749 |
| oracle_s0 | 0.0505 | 0.0567 | 0.0457 | 1.50 | 1.2e-02 | 0.856 | 0.842 |
| pl_s0 | 0.0620 | 0.0697 | 0.0544 | 1.63 | 8.9e-03 | 0.733 | 0.644 |
| pl_s0_R | 0.0679 | 0.0759 | 0.0598 | 1.70 | 9.6e-03 | 0.699 | 0.661 |
| pl_s1 | 0.0600 | 0.0650 | 0.0545 | 1.61 | 8.4e-03 | 0.722 | 0.634 |
| pl_s1_R | 0.0630 | 0.0699 | 0.0569 | 1.64 | 9.7e-03 | 0.718 | 0.683 |
| pl_s2 | 0.0643 | 0.0708 | 0.0585 | 1.66 | 8.7e-03 | 0.705 | 0.619 |
| pl_s3 | 0.0583 | 0.0654 | 0.0522 | 1.59 | 9.2e-03 | 0.754 | 0.696 |
| post_s0 | 0.0381 | 0.0423 | 0.0355 | 1.36 | 1.4e-02 | 0.459 | 0.434 |

### Region 2 (own AP computation, left/right half of the 3072 map)

| map | W (full) | W_L | W_R | ridge ratio | AP_L | AP_R |
|---|---|---|---|---|---|---|
| standard (canon) | 0.0949 | 0.0942 | 0.0986 | 2.04 | 0.873 | 0.910 |
| i5_null_s0 step 100 | 0.0645 | 0.0711 | 0.0559 | 1.67 | 0.423 | 0.319 |
| i5_s0 step 100 | 0.0530 | 0.0569 | 0.0470 | 1.54 | 0.335 | 0.317 |
| i5_s0_cons step 100 | 0.0563 | 0.0616 | 0.0494 | 1.57 | 0.708 | 0.582 |
| i5_s1 step 100 | 0.0588 | 0.0634 | 0.0539 | 1.60 | 0.333 | 0.258 |
| i5_s1_cons step 100 | 0.0558 | 0.0594 | 0.0508 | 1.57 | 0.752 | 0.609 |
| i5_s2 step 100 | 0.0734 | 0.0761 | 0.0695 | 1.78 | 0.405 | 0.369 |
| i5_s2_cons step 100 | 0.0540 | 0.0555 | 0.0510 | 1.55 | 0.766 | 0.628 |
| i5_s3 step 100 | 0.0597 | 0.0668 | 0.0531 | 1.61 | 0.486 | 0.347 |
| i5_s3_cons step 100 | 0.0484 | 0.0496 | 0.0443 | 1.48 | 0.769 | 0.618 |
| none step 0 | 0.0457 | 0.0485 | 0.0419 | 1.46 | 0.744 | 0.613 |
| oracle_s0 step 100 | 0.0456 | 0.0453 | 0.0451 | 1.45 | 0.922 | 0.595 |
| pl_s0 step 100 | 0.0453 | 0.0466 | 0.0437 | 1.45 | 0.746 | 0.590 |
| pl_s1 step 100 | 0.0453 | 0.0452 | 0.0451 | 1.45 | 0.709 | 0.583 |

Region 2, 13 maps: Spearman(-W, AP_R) = +0.500

Reading the tables: among Scroll 1 adapted maps the collapsed or streaky ones (ent_s0 0.076, d3_s* 0.067-0.080, i5_s3 0.078, i5_null 0.086, d2raw 0.199) have W 0.07-0.20 while good ones (oracle 0.051, i5_s1 0.052, i5_s0_img 0.058) sit at 0.05-0.06, and the weak starting map is 0.053 (AP 0.73 / 0.65). But the standard model, the strongest map, has W 0.104 (region 2: 0.095), above every non-collapsed adapted map, with a band holding only 6e-4 of its power (weak maps 1-2e-2). And post_s0 step 100 (AP 0.43) has the lowest W of all (0.038), so W is not monotone in quality either. Region 2 has 13 adapted maps: Spearman(-W, AP_R) = +0.50; the three collapsed region 2 i5 maps (i5_s0/s1/s3, AP_R 0.26-0.35) have W 0.053-0.060, barely above the best map (0.045-0.05): weak separation there.

### 3b. 53 region-1 adaptation checkpoints (HOLD half, 10 frames of 1024 px, mean of per-frame W; same selection and statistic as `holdout.a2_stats`)
`holdout.a2_data()` currently yields 61 checkpoints, not 53, because `pl_s0_R`/`pl_s1_R` (8 checkpoints) were added after the 53-checkpoint set was defined; I report the 53 without `*_R` and, for completeness, all 61.

| set | index (negated) | Spearman with label AP | mean AP change at score-picked step (best possible) | runs where pick loses > 0.01 AP |
|---|---|---|---|---|
| 53 | frame-mean W, 10 HOLD frames | +0.618 | -0.002 (+0.035) | 1 |
| 53 | W of the right half as a whole | +0.636 | -0.002 (+0.035) | 1 |
| 53 | W of the whole map | +0.544 | -0.002 (+0.035) | 1 |
| 53 | ridge ratio | +0.545 | -0.002 (+0.035) | 1 |
| 61 | frame-mean W | +0.562 | -0.002 (+0.037) | 1 |
Against the ADAPT half's AP with W of the left half: +0.663 (53). Restricted to the 38 checkpoints with AP_R > 0.5 the Spearman falls to +0.41 (46 of 61: +0.34): W mostly separates collapsed from healthy, and is a weak ranker of healthy ones. The "selected gain" is about zero because the score-picked step is nearly always the starting map (W is lowest at step 0 and rises with adaptation, including for the runs that improve AP, e.g. i5_s1 W 0.052 -> 0.052 but oracle_s0 0.049 -> 0.047, pl_s* 0.049 -> 0.052-0.062 while AP is flat or falls).

### 3c. Other-scroll maps (33: 23 E6 settings + 10 L3 ladder models; W = mean over 48 frames, label AP = mean over 48 frames, my own AP agrees with `l3_score.truth`)
| subset | Spearman(-W, mean AP) | n |
|---|---|---|
| all 33 | +0.195 (Pearson -0.03) | 33 |
| all excluding k6_nostride | +0.188 | 32 |
| 23 E6 sweep settings | -0.076 | 23 |
| 10 ladder (L3) models | +0.818 (Pearson +0.73) | 10 |
| 7 `main_s*` checkpoints only | +0.821 | 7 |
Ladder values (W, AP): s10 0.061/0.36, s30 0.046/0.37, s80 0.069/0.41, s200 0.052/0.43, s450 0.044/0.48, s800 0.040/0.56, s1200 0.039/0.59; so along a training ladder W falls as the maps go from speckle to blobs (except s30), consistent with the owner's observation. Across the E6 knob sweep W is flat (0.037-0.045) for the settings that change AP most (k3a_rev AP 0.39 W 0.038; k5_sig0.2 AP 0.38 W 0.042); the large W values there are artefacts: k1_s0.5/s1.19 (input rescaling shifts the model's grid lattice into the band: W 0.073/0.060), k6_nostride (W 0.63, AP 0.55). The median over frames gives +0.27 overall. W does not rank sweep settings of a trained model.

### 3d. Benchmark scale (52.5 um/px, 192 px frames)
Computing W on a single Hann-windowed 192 px tile with band 4-9.5 cycles/mm (Nyquist at 52.5 um is 9.5 cycles/mm, so the 6-25 band cannot exist) with `bench.report`; negated W per frame, higher = better:

| band (cycles/mm) | S1 map / frame | E4 sweep (map, knobs) | E5: frames preferring unscaled | E6 map / frame, knobs | ladder L3 map / frame | half-scale preferred of 48 (labels 17) |
|---|---|---|---|---|---|---|
| 4-9.5 | 0.619 / 0.623 | 0.582, 3/5 | 29 | 0.419 / 0.487, 2/5 | 0.727 / 0.656 | 34 |
| 3-9.5 | 0.636 / 0.631 | 0.610, 3/5 | 25 | 0.461 / 0.490, 1/5 | 0.727 / 0.688 | 37 |
It is computable but too coarse to be meaningful: the band has 4-9.5 cycles/mm, the periods of the fibre ridge's peak (40-65 um) are below Nyquist (105 um) and only its upper-frequency tail is left, overlapping with text edges; concordance is 0.42-0.64 (chance 0.5) except the ladder (0.73, same as at full resolution), and it prefers the half-scale maps in 34-37 of 48 frames (labels 17). Rows were saved by `bench.report` in `bench_results.json`.

## 4. Can the weave be removed?
Notch: S estimated from the map itself (tile-averaged); per ring (integer radius, smoothed over +-2 rings) gain g(r) = min(1, sqrt(mean_off S / mean_wedge S)) for r >= 6 cycles/mm (ramp from 4), applied inside the +-5 deg axis wedges (cosine taper to 8 deg), 1 elsewhere; this pulls the wedge down to the off-axis level and removes the lattice spots on the axes (it does not touch the diagonal spots). Applied to the whole padded map (reflect padding, 96 px). Controls: (a) Gaussian blur whose sigma is chosen so that the removed share of variance E equals the notch's; (b) the same gain applied in wedges rotated by 20 and 45 degrees (this removes less energy, since the true ridges are not there). A stronger variant ("notch0") zeroes the wedge for r >= 6 cycles/mm. A fixed 16 px blur (the earlier-found 3 px at 192 px scale) is listed for reference. AP is the label AP (my AP agrees with eval.json to about 0.003; 'L'/'R' = left/right half of the 3072 map for regions, mean over 48 frames for other scrolls). Full tables: `q4_tables.md`.

Matched-energy notch, change in AP (a):
| map | E removed | dAP notch L / R | dAP matched blur L / R | dAP rot20 | dAP rot45 |
|---|---|---|---|---|---|
| R1 weak (AP 0.728 / 0.653) | 0.0008 | +0.0010 / +0.0009 | +0.0004 / +0.0004 | +0.0006 / +0.0005 | +0.0005 / +0.0004 |
| R2 weak (0.744 / 0.613) | 0.0009 | +0.0008 / +0.0006 | +0.0003 / +0.0002 | +0.0005 / +0.0004 | +0.0004 / +0.0003 |
| R1 ent_s0 100 (collapsed) | 0.0004 | +0.0001 / 0.0000 | 0.0000 / -0.0001 | 0.0000 | -0.0001 / 0.0000 |
| R1 standard (0.888 / 0.925) | 0.0002 | -0.0007 / +0.0005 | +0.0009 / +0.0017 | +0.0006 / +0.0010 | +0.0006 / +0.0010 |
| other-scroll public model E6/base (mean AP 0.5885) | 0.0004 | +0.0003 | +0.0004 | +0.0002 | +0.0002 |
| ladder s10 / s30 / s80 (AP 0.36 / 0.37 / 0.41) | 0.014 / 0.012 / 0.017 | +0.0003 / +0.0005 / +0.0013 | +0.0000 / +0.0001 / +0.0012 | +0.0001 / +0.0003 / +0.0005 | +0.0001 / +0.0002 / +0.0005 |
| ladder s200 / s450 / s800 / s1200 | 0.003 / 0.002 / 0.001 / 0.001 | +0.0005 / +0.0006 / +0.0005 / +0.0005 | +0.0006 / +0.0005 / +0.0004 / +0.0004 | +0.0003 | +0.0002-0.0003 |

Full removal of the wedges (b), change in AP:
| map | E removed | notch0 | matched blur | notch0 rot20 | notch0 rot45 | blur 16 px |
|---|---|---|---|---|---|---|
| R1 weak, L / R | 0.0066 | +0.0019 / +0.0016 | +0.0038 / +0.0033 | +0.0012 / +0.0011 | +0.0010 / +0.0009 | +0.0506 / +0.0526 |
| R2 weak, L / R | 0.0083 | +0.0019 / +0.0015 | +0.0037 / +0.0032 | +0.0013 / +0.0009 | +0.0010 / +0.0010 | +0.0600 / +0.0515 |
| R1 ent_s0 (collapsed), L / R | 0.0029 | +0.0003 / +0.0002 | +0.0004 / +0.0005 | -0.0001 / 0.0000 | -0.0002 / 0.0000 | +0.0245 / +0.0172 |
| R1 d3_s1 (streaky), L / R | 0.0059 | +0.0006 / +0.0007 | +0.0010 / +0.0021 | +0.0001 / +0.0005 | +0.0001 / +0.0005 | +0.0438 / +0.0453 |
| E6/base (AP 0.5885) | - | +0.0004 | +0.0018 | +0.0003 | +0.0003 | +0.0177 |
| ladder, 10 models (min - max) | - | +0.0007 - +0.0021 | +0.0015 - +0.0063 | +0.0002 - +0.0011 | +0.0003 - +0.0011 | +0.027 - +0.049 |
Examples: ladder s30 (AP 0.3725) +0.0012 / +0.0034 / +0.0043 for notch0 / matched blur / 16 px blur; s1200 (0.5939) +0.0011 / +0.0029 / +0.0298.

Reading: the notch removes the weave (W goes from 0.05-0.10 to about 0.000) but changes AP by only +0.0005 to +0.002 (largest for the weak Scroll 1 maps, which paint the most weave), about twice as much as the same shape of wedge rotated by 20 or 45 degrees (so the axes are the right ones; note the rotated wedges remove less energy), but never more than an energy-matched Gaussian blur (the matched blur wins by 0.0005-0.004), and about 25-50x less than the 16 px blur (+0.02-0.06), which is where the earlier 3 px finding comes from. The weave has too little energy (0.03-0.9% of the variance) for removing it to matter for AP; AP gains from smoothing come from suppressing broader, blob-scale noise, not the fibre texture. Visual impression (not quantified): much of what the eye reads as weave in the weak maps is low-frequency horizontal streaking (below 6 cycles/mm), which the notch deliberately leaves alone.

## 5. Differentiable version
`code/scoring_eval/hw/weave/weave_torch.py`: `weave_energy(P, pitch_um=9.6, T=None, band=(6,25), hw=5, reduction="none")`, P [B,1,H,W] probabilities, returns the index per sample [B] (or the mean), with gradients. It uses `F.unfold` to take T x T tiles at step T/2 (T = 512, or 256 if the image is smaller than 512 px; 256 px crops give a noisier estimate, with a coarser angular grid at the low end of the band), the same Hann window, band, +-5 deg wedges, 15 deg gap and ring-matched weights (the mask is built by the numpy code, so the two cannot drift), with the per-sample tile energy pooled exactly as in the numpy index. Axes: image axes (fx axis = vertical fibres, fy axis = horizontal fibres); band 6-25 cycles/mm = 0.058-0.24 cycles/px at 9.6 um/px. Use as a penalty: lower = less weave. Verification (`verify_torch.log`): runs on CUDA; value 0.0596557 vs numpy 0.0596556 on a 1024 px crop; max abs difference over the 61 checkpoints' HOLD-frame means 1e-8; Spearman with the numpy index 1.000 (and therefore the same +0.562/+0.618 correlations with AP); gradient is nonzero (norm 0.047 on a 1024 crop) and a step of lr x grad lowers the index (0.0597 -> 0.0575 with lr 1, -> 0.038 with lr 10, pixel change of 3e-4 per pixel); random noise gives about 0 (-0.017..0.018 on 256 px crops).

## Reading
* Is the weave directly detectable? Yes in the CT (strong axis-aligned ridge, horizontal fibres dominating, 3.6x off-axis level at 15-20 cycles/mm, no discrete pitch), and as a weaker version in the maps. It is a ridge in the 2-D spectrum, so an angular statistic is the right detector; a spectral peak at a fibre pitch does not exist at 9.6 um/px.
* As a quality signal: modest and family-specific. It flags collapsed and streaky adaptation checkpoints (Spearman 0.62 with HOLD AP over 53 checkpoints, 0.82 along the training ladder), but does not select better checkpoints (selected gain -0.002 vs best possible +0.035) and does not rank sweep settings of a trained model (E6: -0.08). As a penalty it would push the adapted model away from fibre-texture collapse, but also away from nothing in particular otherwise; it can be minimised by blurring, by uniform maps, or by making text edges the only fine structure.
* Failure cases found: (1) straight text edges: the standard model has W 0.10, higher than weak/oracle maps (0.05), because after training the only fine-scale power left is the axis-aligned edges of letters (band share of power 6e-4); the index does not separate fibres from letter strokes in the map alone, only by the band; (2) artefacts of the network (stride lattice, k1 input rescale shifting it into the band, k6_nostride W 0.63); (3) overly smooth maps: when the band holds negligible power W is dominated by window leakage along the axes (a 16 px blurred weak map has W 0.74; Blackman-Harris instead of Hann gives 0.91): the index needs a floor on band share of power, or on band power; (4) it is a share, not an amount: the collapsed region 2 maps (AP 0.26-0.35) have W 0.053-0.060, barely above healthy maps; (5) single-map orientation is unreliable for blobby maps; fixed image axes are used.
* Not shown: that the model's weave is the CT's actual fibres (no coherence); that removing the weave helps AP (it does not beat blurring); that the index works at the 52.5 um benchmark scale (0.62-0.64 on Scroll 1 maps, below 0.5 on E6 frames/knobs, too coarse).

## Deviations from the brief
* Coherence is reported only as a negative control result (noise floor) and not as a figure.
* The 53-checkpoint set is now 61 in the repository; I report both.
* Pitch: a single fibre pitch could not be measured (no spectral peak); I report the frequency range of maximum axis ridge contrast.
* The CT planes are 9.6 um/px downsampled; the other scrolls have no CT here, so their axes and pitch come from map spectra only.
* Region 2 AP computed by me (left/right half), eval txt files not parsed; matches eval_none (0.744/0.612).
* The rotated-notch controls remove less energy than the real notch (not energy-matched).
* `holdout.a2_data` was not called (it needs soft ranks and a GPU model); key/ap were rebuilt with the same loop from eval.json and `holdout.a2_stats` was used unchanged.
