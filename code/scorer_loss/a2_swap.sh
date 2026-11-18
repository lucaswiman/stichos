#!/bin/bash
# Swapped halves: adapt on the RIGHT half of the Scroll 1 region, so the LEFT half ("ADAPT" in eval.json) is the untouched one. Resumable.
cd /home/lucaswiman/personal/scrollprize
P=".venv/bin/python -I"; A=outputs/scorer_loss/A2
run() { arm=$1; shift; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --side right "$@" > $A/train_$arm.txt 2>&1; [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm > $A/eval_$arm.txt 2>&1; echo "done $arm $(date +%H:%M)"; }
for seed in 0 1 2 3; do run i5_s${seed}_consR --loss i5 --cons 3 --seed $seed --tag _consR; done
for seed in 0 1; do run pl_s${seed}_R --loss pl --seed $seed --tag _R; done
