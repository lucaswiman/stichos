#!/bin/bash
# More seeds of one label-file adaptation. usage: seed_run.sh REGION LABFILE NAME "1 2"   -> arms oracle_s<seed>_<NAME>, results in apply/<region>.json as <NAME>_s<seed>
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; reg=$1; lab=$2; N=$3
if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
for sd in $4; do arm=oracle_s${sd}_$N
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss oracle --seed $sd --labfile $lab --tag _$N > $A/train_$arm.txt 2>&1
  [ -f $A/$arm/step100.pt ] && args="$args ${N}_s$sd=$A/$arm/step100.pt"
done
$P code/scorer_loss/apply_weights.py $args >> $S/seed_$reg.txt 2>&1; echo "done $reg $N $(date +%H:%M)"; grep "${N}_s" $S/seed_$reg.txt | cut -c1-120
