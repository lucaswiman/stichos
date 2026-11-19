#!/bin/bash
# More seeds and a dose arm for the leave-one-scroll-out test (bl_run.sh had one seed per arm; seed-to-seed spread of the weak model is 0.02-0.06 AP).
# usage: bl_seeds.sh 0814|0841|0009B   -> per held-out scroll: two other scrolls alone, + Scroll 1 regions 1-2 (72 tiles), + all nine regions (254 tiles); seeds 0-2.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; C=$PWD/outputs/scoring_eval/L3/cache; CK=outputs/scoring_eval/L3/ckpt; L=outputs/scorer_loss; X=$1
tr() { name=$1; seed=$2; shift 2; tag=_$name; [ -e $CK/$name/step01200.pt ] && return
  for try in 1 2 3 4 5 6; do [ -f $CK/main$tag/step01200.pt ] && break; env "$@" $P code/scoring_eval/l3_train.py --arm main --steps 1200 --ckpts 1200 --seed $seed --tag $tag > $L/bl_train$tag.txt 2>&1; [ -f $CK/main$tag/step01200.pt ] || sleep 120; done
  [ -f $CK/main$tag/step01200.pt ] && { ln -sfn main$tag $CK/$name; echo "trained $name $(date +%H:%M)"; } || echo "FAILED $name $(date +%H:%M)"; }
base() { tr no${X}_s$1 $1 L3_EXCLUDE=$X; }; nine() { tr no${X}_plusS1_s$1 $1 L3_EXCLUDE=$X L3_EXTRA=$C/s1_all; }; two() { tr no${X}_plusS1r12_s$1 $1 L3_EXCLUDE=$X L3_EXTRA=$C/s1_r12; }
base 1; nine 1; two 0; base 2; nine 2; two 1; two 2
echo "stream $X done $(date +%H:%M)"
