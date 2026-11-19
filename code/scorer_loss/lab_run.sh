#!/bin/bash
# Adapt the ink model on label files written by a handwriting model (letterseg_eval.py): left half adapted, right half untouched, seed 0.
# usage: lab_run.sh TAG KIND1,KIND2 r1 r2 ...    label file = outputs/letterseg/lab_<KIND>_<TAG>_<region>.npy
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; KINDS=${2//,/ }; shift 2
for reg in "$@"; do
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
  for k in $KINDS; do arm=oracle_s0_ls${k}_$T
    [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss oracle --seed 0 --labfile outputs/letterseg/lab_${k}_${T}_$reg.npy --tag _ls${k}_$T > $A/train_$arm.txt 2>&1
    [ -f $A/$arm/step100.pt ] && args="$args ls_${k}_$T=$A/$arm/step100.pt"
  done
  $P code/scorer_loss/apply_weights.py $args >> $S/lab_$reg.txt 2>&1; echo "done $reg $T $(date +%H:%M)"; grep "ls_.*$T" $S/lab_$reg.txt | cut -c1-120
done
