#!/bin/bash
# Extra seeds for the A2 pseudo-label (PL) and D3 arms, to see whether the single-seed gains are noise. Sequential (GPU is shared).
cd /home/lucaswiman/personal/scrollprize
P=".venv/bin/python -I"; A=outputs/scorer_loss/A2
for spec in "pl 1" "pl 2" "pl 3" "d3 2" "d3 3"; do
  set -- $spec; arm="$1_s$2"
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss $1 --seed $2 > $A/train_$arm.log 2>&1
  [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm > $A/eval_$arm.log 2>&1
  echo "done $arm $(date +%H:%M)"
done
