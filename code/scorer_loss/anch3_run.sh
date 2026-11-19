#!/bin/bash
# Third anchored batch (2026-11-19, user: "we could normalize the gradients so they are closer to each other in magnitude").
#   gradanchbal : handwriting gradient and anchor gradient each scaled to length 1, added 1:1
#   gradanchproj: the same, and the part of the handwriting gradient that conflicts with the anchor gradient removed first
# usage: anch3_run.sh LETTERSEG_TAG REGION    (waits for the second batch on that region to finish)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; reg=$2
until grep -q "^done" $S/anch2_run_$reg.out 2>/dev/null; do sleep 30; done
if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
run() { name=$1; shift; arm=ls_s0_${name}_$T; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed 0 --lstag $T --tag _${name}_$T "$@" > $A/train_$arm.txt 2>&1; args="$args $name=$A/$arm/step100.pt"; echo "trained $reg $name $(date +%H:%M)"; }
run gradanchbal --lsctr 1 --lscert 0.3 --anch 1 --anchbal 1
run gradanchproj --lsctr 1 --lscert 0.3 --anch 1 --anchbal 1 --anchproj
$P code/scorer_loss/anch_eval.py $args 2>&1 | grep -v "Warn\|vv = " > $S/anch3_$reg.txt; echo "done $reg $(date +%H:%M)"; cat $S/anch3_$reg.txt
