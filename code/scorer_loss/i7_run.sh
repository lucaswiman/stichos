#!/bin/bash
# Adaptation with the gradient of an Idea 7 scorer (trained on uninked weave / weave-copying maps) in place of Idea 5. usage: i7_run.sh r1|r2 TAG(idea7_weave|idea7_maze_r1|...) SHORT(i7w|i7m1|...)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; T=$1; TAG=$2; SH=$3; [ "$T" = r2 ] && export A2_REGION=r2; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}
while [ ! -f outputs/scoring_eval/HW/idea5/${TAG}_head4.pt ]; do sleep 30; done
run() { arm=$1; shift; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py "$@" > $A/train_$arm.txt 2>&1
  for e in $arm ${arm}_ema; do [ -f $A/$e/step100.pt ] || continue; [ -f $A/$e/eval.json ] || $P code/scorer_loss/a2_eval.py $e > $A/eval_$e.txt 2>&1; done; echo "done $T $arm $(date +%H:%M)"; }
for seed in 0 1 2 3; do run i5_s${seed}_$SH --loss i5 --i5tag $TAG --ema 0.9 --tag _$SH --seed $seed; done
for seed in 0 1; do run i5_s${seed}_cons_$SH --loss i5 --i5tag $TAG --cons 3 --ema 0.9 --tag _cons_$SH --seed $seed; done
$P code/scorer_loss/dense_eval.py > /dev/null 2>&1
