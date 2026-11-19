#!/bin/bash
# Test of the 'seed signal' explanation: on region 2 the left half (where the adaptation trained) is where the weak model starts worst
# (agreement with the standard map 0.28, against 0.41-0.44 for the other three halves). Adapt on region 2's RIGHT half instead.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; export A2_REGION=r2; A=outputs/scorer_loss/A2_r2
for seed in 0 1; do
  for v in "_consR --cons 3" "_R"; do set -- $v; tag=$1; shift; arm=i5_s${seed}${tag}
    [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss i5 "$@" --side right --tag $tag --seed $seed > $A/train_$arm.txt 2>&1
    [ -f $A/$arm/eval.json ] || $P code/scorer_loss/a2_eval.py $arm > $A/eval_$arm.txt 2>&1; echo "done r2 $arm $(date +%H:%M)"; done; done
$P code/scorer_loss/dense_eval.py > /dev/null 2>&1
