#!/bin/bash
# Idea 5 score as a training signal in the A2 adaptation experiment: two seeds on real input, one on block-shuffled input (null). Resumable.
cd /home/lucaswiman/personal/scrollprize
P=".venv/bin/python -I"; A=outputs/scorer_loss/A2
for spec in "0 " "1 " "0 --null"; do
  set -- $spec; seed=$1; nul=$2; arm="i5${nul:+_null}_s$seed"
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss i5 --seed $seed $nul > $A/train_$arm.txt 2>&1
  [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm $nul > $A/eval_$arm.txt 2>&1
  echo "done $arm $(date +%H:%M)"
done
$P code/scorer_loss/a2_i5_summary.py
