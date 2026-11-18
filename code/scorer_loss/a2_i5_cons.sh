#!/bin/bash
# Idea 5 gradient with the coarse-agreement regulariser (--cons 3), same four seeds as the unregularised runs. Waits for the earlier batch.
cd /home/lucaswiman/personal/scrollprize
P=".venv/bin/python -I"; A=outputs/scorer_loss/A2
while pgrep -f a2_i5_more.sh > /dev/null; do sleep 20; done
for seed in 0 1 2 3; do arm=i5_s${seed}_cons
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss i5 --seed $seed --cons 3 --tag _cons > $A/train_$arm.txt 2>&1
  [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm > $A/eval_$arm.txt 2>&1; echo "done $arm $(date +%H:%M)"
done
$P code/scorer_loss/a2_i5_summary.py
