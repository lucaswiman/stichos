#!/bin/bash
# Adaptation experiment on the second Scroll 1 region (A2_REGION=r2): Idea 5 gradient with and without coarse agreement, pseudo-labels, real labels, scrambled input.
cd /home/lucaswiman/personal/scrollprize; export A2_REGION=r2
P=".venv/bin/python -I"; A=outputs/scorer_loss/A2_r2; mkdir -p $A
[ -f outputs/scorer_loss/pilot_r2/canon.npy ] || $P code/scorer_loss/r2_make.py > $A/make.txt 2>&1
run() { arm=$1; nul=$2; shift 2; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py "$@" > $A/train_$arm.txt 2>&1; [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm $nul > $A/eval_$arm.txt 2>&1; echo "done $arm $(date +%H:%M)"; }
[ -f $A/none/eval.json ] || $P code/scorer_loss/a2_eval.py none --steps 0 > $A/eval_none.txt 2>&1
for seed in 0 1 2 3; do run i5_s${seed}_cons "" --loss i5 --cons 3 --seed $seed --tag _cons; done
for seed in 0 1 2 3; do run i5_s${seed} "" --loss i5 --seed $seed; done
for seed in 0 1; do run pl_s${seed} "" --loss pl --seed $seed; done
run oracle_s0 "" --loss oracle --seed 0
run i5_null_s0 --null --loss i5 --seed 0 --null
$P code/scorer_loss/a2_i5_summary.py; $P code/scorer_loss/a2_stopping.py
