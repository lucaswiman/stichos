#!/bin/bash
# Frame selection test (a2_adapt.py --sel 0.33): train only on the third of frames whose starting map the scorer rates highest. usage: sel_run.sh r1|r2
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; T=$1; [ "$T" = r2 ] && export A2_REGION=r2; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}
run() { arm=$1; shift; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py "$@" > $A/train_$arm.txt 2>&1
  for e in $arm ${arm}_ema; do [ -f $A/$e/step100.pt ] || continue; [ -f $A/$e/eval.json ] || $P code/scorer_loss/a2_eval.py $e > $A/eval_$e.txt 2>&1; done; echo "done $T $arm $(date +%H:%M)"; }
for seed in 0 1 2 3; do run i5_s${seed}_cons_sel --loss i5 --cons 3 --sel 0.33 --ema 0.9 --tag _cons_sel --seed $seed; done
for seed in 0 1; do run i5_s${seed}_sel --loss i5 --sel 0.33 --tag _sel --seed $seed; done
$P code/scorer_loss/dense_eval.py > /dev/null 2>&1
