#!/bin/bash
# Fourth batch: the handwriting scorer keeps learning during adaptation (a2_adapt.py --adv). usage: reg_matrix4.sh r1|r2   (resumable)
#   i5_sS_cons_adv       Idea 5 gradient + coarse agreement + online heads, 4 seeds (each also saves the moving-average weights as ..._ema)
#   i5_sS_adv            the same without the coarse-agreement anchor, 2 seeds: do the online heads alone prevent collapse?
#   i5_null_s0_cons_adv  scrambled-input control
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; T=$1; [ "$T" = r2 ] && export A2_REGION=r2; A=outputs/scorer_loss/A2${A2_REGION:+_$A2_REGION}
while [ ! -f $A/pplf_s1/eval.json ]; do sleep 60; done      # after the third batch on this region
run() { arm=$1; shift; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py "$@" > $A/train_$arm.txt 2>&1
  for e in $arm ${arm}_ema; do [ -f $A/$e/step100.pt ] || continue; [ -f $A/$e/eval.json ] || $P code/scorer_loss/a2_eval.py $e $NULLF > $A/eval_$e.txt 2>&1; done; echo "done $T $arm $(date +%H:%M)"; }
NULLF=""
for seed in 0 1 2 3; do run i5_s${seed}_cons_adv --loss i5 --cons 3 --adv 1e-3 --ema 0.9 --tag _cons_adv --seed $seed; done
for seed in 0 1; do run i5_s${seed}_adv --loss i5 --adv 1e-3 --ema 0.9 --tag _adv --seed $seed; done
NULLF="--null"; run i5_null_s0_cons_adv --loss i5 --cons 3 --adv 1e-3 --null --tag _cons_adv --seed 0
