#!/bin/bash
# Pseudo-labels from a map-only refiner, used to adapt the ink model (left half adapted, right half untouched), seed 0.
#   pplp = labels taken from the refined map (ink where it is >= 0.6, background where <= 0.1)
#   pplf = the weak map's own pseudo-labels, with ink the refiner rejects turned into background
# usage: ref_run.sh REFINER_TAG SHORT r1 r2 ...     REFINER_TAG = file outputs/scoring_eval/HW/idea4/cleaner_<tag>.pt; SHORT names the arm
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; N=$2; shift 2
for reg in "$@"; do
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
  for loss in ${LOSSES:-pplp pplf}; do arm=${loss}_s0_$N
    [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss $loss --seed 0 --cleaner $T --tag _$N > $A/train_$arm.txt 2>&1
    [ -f $A/$arm/step100.pt ] && args="$args ref_${loss}_$N=$A/$arm/step100.pt"
  done
  $P code/scorer_loss/apply_weights.py $args >> $S/ref_$reg.txt 2>&1; echo "done $reg $N $(date +%H:%M)"; grep "ref_.*$N" $S/ref_$reg.txt | cut -c1-120
done
