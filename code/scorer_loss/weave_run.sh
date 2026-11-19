#!/bin/bash
# Weave-copy penalty test (a2_adapt.py --weave 1). usage: weave_run.sh r1|r2
#   i5_sS_weave        Idea 5 gradient + weave penalty, no coarse-agreement anchor, 4 seeds (without the penalty: region 2 collapses 4/4, region 1 1/4)
#   i5_sS_cons_weave   Idea 5 gradient + coarse agreement + weave penalty, 2 seeds
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; T=$1; [ "$T" = r2 ] && export A2_REGION=r2; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}
run() { arm=$1; shift; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py "$@" > $A/train_$arm.txt 2>&1
  for e in $arm ${arm}_ema; do [ -f $A/$e/step100.pt ] || continue; [ -f $A/$e/eval.json ] || $P code/scorer_loss/a2_eval.py $e > $A/eval_$e.txt 2>&1; done; echo "done $T $arm $(date +%H:%M)"; }
for seed in 0 1 2 3; do run i5_s${seed}_weave --loss i5 --weave 1 --ema 0.9 --tag _weave --seed $seed; done
for seed in 0 1; do run i5_s${seed}_cons_weave --loss i5 --cons 3 --weave 1 --ema 0.9 --tag _cons_weave --seed $seed; done
$P code/scorer_loss/dense_eval.py > /dev/null 2>&1
