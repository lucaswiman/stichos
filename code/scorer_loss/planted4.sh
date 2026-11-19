#!/bin/bash
# Label-free removal of real ink from the noise, by cross-fitting (test regions r1, r2 are never used):
#   stage 1: model A (noise r3,r4,r5) marks suspected ink in r6,r8,r9; model B (noise r6,r8,r9) marks it in r3,r4,r5   (400 steps each)
#   stage 2: one model with noise from all six, the suspected ink left out of the loss; tested on r1, r2
cd /home/lucaswiman/personal/scrollprize; O=outputs/scorer_loss/planted; P=".venv/bin/python -I code/scorer_loss/planted.py"
PL_MODEL=depth PL_TAG=_x $P letter r6,r8,r9 r3,r4,r5 400 0 > $O/log4_A.txt 2>&1 &
PL_MODEL=depth PL_TAG=_x $P letter r3,r4,r5 r6,r8,r9 400 0 > $O/log4_B.txt 2>&1 & wait
mkdir -p $O/sus; for r in r6 r8 r9; do cp $O/planted_letter_r6-r8-r9_r3,r4,r5_s0_depth_x_$r.npy $O/sus/$r.npy; done; for r in r3 r4 r5; do cp $O/planted_letter_r3-r4-r5_r6,r8,r9_s0_depth_x_$r.npy $O/sus/$r.npy; done
for thr in 0.3 0.5; do PL_MODEL=depth PL_IGNFILE=$O/sus/{reg}.npy PL_IGNTHR=$thr PL_TAG=_t$thr $P letter r1,r2 r3,r4,r5,r6,r8,r9 900 0 > $O/log4_stage2_t$thr.txt 2>&1 & done; wait
grep -h "stroke AUROC\|^r" $O/log4_stage2_*.txt | cut -c1-230
