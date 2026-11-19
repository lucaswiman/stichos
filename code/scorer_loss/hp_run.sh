#!/bin/bash
# Adaptation on CT with the coarse lattice removed (A2_CTF=high8: everything coarser than ~0.08 mm subtracted; ct_highpass.py showed the
# starting model reads ink at least as well on it). Question: does the Idea 5 gradient still collapse into the weave maze? usage: hp_run.sh r1|r2
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; T=$1; [ "$T" = r2 ] && export A2_REGION=r2; export A2_CTF=high8; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}_high8; mkdir -p $A
while [ ! -f outputs/scorer_loss/A2_r2/i5_s1_R/eval.json ]; do sleep 30; done
[ -f $A/none/eval.json ] || $P code/scorer_loss/a2_eval.py none > $A/eval_none.txt 2>&1
run() { arm=$1; shift; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py "$@" > $A/train_$arm.txt 2>&1
  for e in $arm ${arm}_ema; do [ -f $A/$e/step100.pt ] || continue; [ -f $A/$e/eval.json ] || $P code/scorer_loss/a2_eval.py $e > $A/eval_$e.txt 2>&1; done; echo "done $T high8 $arm $(date +%H:%M)"; }
for seed in 0 1 2 3; do run i5_s${seed} --loss i5 --ema 0.9 --seed $seed; done
for seed in 0 1 2 3; do run i5_s${seed}_cons --loss i5 --cons 3 --ema 0.9 --tag _cons --seed $seed; done
$P code/scorer_loss/dense_eval.py > $A/dense_table.txt 2>&1
