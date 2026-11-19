#!/bin/bash
# Retrain the weak ink model on fibre-filtered CT (two seeds) and an extra unfiltered seed, then compare. Resumable.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; CK=outputs/scoring_eval/L3/ckpt; C=outputs/scoring_eval/L3/cache
[ -f $C/ct_ridge_tilt.npy ] || { echo "filtered tiles not ready"; exit 1; }
[ -f $CK/main_s1/step01200.pt ] || $P code/scoring_eval/l3_train.py --arm main --steps 1200 --ckpts 1200 --seed 1 --tag _s1 > outputs/scorer_loss/wtrain_main_s1.txt 2>&1
for seed in 0 1; do [ -f $CK/main_ridge_s$seed/step01200.pt ] || L3_CT=$PWD/$C/ct_ridge.npy $P code/scoring_eval/l3_train.py --arm main --steps 1200 --ckpts 1200 --seed $seed --tag _ridge_s$seed > outputs/scorer_loss/wtrain_ridge_s$seed.txt 2>&1; done
$P code/scorer_loss/wtrain_eval.py
