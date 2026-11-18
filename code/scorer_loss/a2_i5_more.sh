#!/bin/bash
# More seeds of the Idea 5 gradient arm, and the same arm with the control scorers (generic / untrained frozen backbone). Resumable.
cd /home/lucaswiman/personal/scrollprize
P=".venv/bin/python -I"; A=outputs/scorer_loss/A2
run() { arm=$1; shift; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss i5 "$@" > $A/train_$arm.txt 2>&1; [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm > $A/eval_$arm.txt 2>&1; echo "done $arm $(date +%H:%M)"; }
run i5_s2 --seed 2
run i5_s3 --seed 3
run i5_s0_rnd --seed 0 --i5tag idea5_linear_random --tag _rnd
run i5_s1_rnd --seed 1 --i5tag idea5_linear_random --tag _rnd
run i5_s0_img --seed 0 --i5tag idea5_linear_imagenet --tag _img
run i5_s1_img --seed 1 --i5tag idea5_linear_imagenet --tag _img
$P code/scorer_loss/a2_i5_summary.py
