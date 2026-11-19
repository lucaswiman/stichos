#!/bin/bash
# Regenerate the fibre-filtered training tiles (full-range axis search), wait for the extra unfiltered seed, then train and compare.
cd /home/lucaswiman/personal/scrollprize; C=outputs/scoring_eval/L3/cache; CK=outputs/scoring_eval/L3/ckpt
[ -f $C/ct_ridge_tilt.npy ] || .venv/bin/python -I code/scorer_loss/wtrain_prep.py > outputs/scorer_loss/wtrain_prep.txt 2>&1
while [ ! -f $CK/main_s1/step01200.pt ]; do sleep 30; done
./code/scorer_loss/wtrain_run.sh
