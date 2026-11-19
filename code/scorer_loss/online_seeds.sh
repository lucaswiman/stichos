#!/bin/bash
# more seeds of route 1 with traces refreshed every step. usage: online_seeds.sh LETTERSEG_TAG REGION "1 2"
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; reg=$2
if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
for sd in $3; do arm=ls_s${sd}_online_$T
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed $sd --lstag $T --tag _online_$T --lsctr 0 --lscert 0 --lslab 1 > $A/train_$arm.txt 2>&1
  [ -f $A/$arm/step100.pt ] && args="$args ls_online_${T}_s$sd=$A/$arm/step100.pt"
done
$P code/scorer_loss/apply_weights.py $args >> $S/ls_$reg.txt 2>&1; echo "done $reg $(date +%H:%M)"; grep "ls_online_${T}_s" $S/ls_$reg.txt | cut -c1-120
