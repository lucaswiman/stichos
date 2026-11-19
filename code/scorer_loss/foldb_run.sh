#!/bin/bash
# Tracing route on a region with a given LetterSeg model: one static round (seeds 0-2) and traces refreshed every step (seed 0).
# usage: foldb_run.sh LETTERSEG_TAG REGION
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; reg=$2; L=outputs/letterseg
if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
$P code/letters_truth/letterseg_label.py $T $reg $S/wtl/P0_$reg.npy $L/lab_loop1_${T}_$reg.npy 2>&1 | grep "labels from"
for sd in 0 1 2; do arm=oracle_s${sd}_loop1_$T
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss oracle --seed $sd --labfile $L/lab_loop1_${T}_$reg.npy --tag _loop1_$T > $A/train_$arm.txt 2>&1
  [ -f $A/$arm/step100.pt ] && args="$args static_${T}_s$sd=$A/$arm/step100.pt"
done
arm=ls_s0_online_$T; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed 0 --lstag $T --tag _online_$T --lsctr 0 --lscert 0 --lslab 1 > $A/train_$arm.txt 2>&1
[ -f $A/$arm/step100.pt ] && args="$args refreshed_${T}_s0=$A/$arm/step100.pt"
$P code/scorer_loss/apply_weights.py $args >> $S/foldb_$reg.txt 2>&1; echo "done $reg $(date +%H:%M)"; grep "static_\|refreshed_" $S/foldb_$reg.txt | cut -c1-120
