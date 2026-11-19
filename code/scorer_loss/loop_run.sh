#!/bin/bash
# Self-training loop with the handwriting model as the labeller (no human labels):
#   round k: LetterSeg traces ink on the current map of the region -> label file -> the ink model is adapted on the left half from the
#   starting weights with those labels -> new map of the whole region. Round 1 starts from the weak model's map.
# usage: loop_run.sh LETTERSEG_TAG REGION ROUNDS [NAME=loop]
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; reg=$2; K=$3; N=${4:-loop}; L=outputs/letterseg
if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; map=$S/wtl/P0_$reg.npy
for k in $(seq 1 $K); do arm=oracle_s0_${N}${k}_$T
  $P code/letters_truth/letterseg_label.py $T $reg $map $L/lab_${N}${k}_${T}_$reg.npy 2>&1 | grep "labels from"
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss oracle --seed 0 --labfile $L/lab_${N}${k}_${T}_$reg.npy --tag _${N}${k}_$T > $A/train_$arm.txt 2>&1
  $P code/scorer_loss/apply_weights.py ${N}${k}_$T=$A/$arm/step100.pt >> $S/loop_$reg.txt 2>&1; grep "${N}${k}_$T" $S/loop_$reg.txt | tail -n 1 | cut -c1-120
  $P code/scorer_loss/save_map.py ${N}${k}_$T=$A/$arm/step100.pt > /dev/null 2>&1; map=$S/maps/${reg}_${N}${k}_$T.npy
done; echo "done $reg $(date +%H:%M)"
