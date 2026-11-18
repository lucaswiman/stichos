#!/bin/bash
# Idea 6: pseudo-labels passed through the handwriting cleaner, in the A2 adaptation experiment. Resumable. usage: a2_ppl.sh [cleaner_tag=v2] [seeds="0 1"]
cd /home/lucaswiman/personal/scrollprize
P=".venv/bin/python -I"; A=outputs/scorer_loss/A2; CT=${1:-v2}; SEEDS=${2:-"0 1"}
for seed in $SEEDS; do for loss in pplf pplp; do
  arm="${loss}_s${seed}"
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss $loss --seed $seed --cleaner $CT > $A/train_$arm.txt 2>&1
  [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm > $A/eval_$arm.txt 2>&1
  echo "done $arm $(date +%H:%M)"
done; done
$P code/scorer_loss/a2_ppl_summary.py
