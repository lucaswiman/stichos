#!/bin/bash
# Second anchored batch (2026-11-19). First batch showed the handwriting gradient is 10-100x larger than the anchor's, so weight 1 cannot bind.
#   eval of the first batch (grad, anchonly, gradanch, gradanchlet), then
#   gradanch100 : handwriting gradient + ink anchor on the other scrolls at weight 100 (anchor larger than the target term from the first step)
#   traceanch3  : traces refreshed every step + ink anchor at weight 3 (both are ordinary ink losses of similar size)
# usage: anch2_run.sh LETTERSEG_TAG REGION
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; reg=$2
if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi
args="grad=$A/ls_s0_grad_$T/step100.pt anchonly=$A/spec_s0_anchonly_$T/step100.pt gradanch=$A/ls_s0_gradanch_$T/step100.pt gradanchlet=$A/ls_s0_gradanchlet_$T/step100.pt refreshed=$A/ls_s0_online_$T/step100.pt"
run() { name=$1; shift; arm=ls_s0_${name}_$T; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed 0 --lstag $T --tag _${name}_$T "$@" > $A/train_$arm.txt 2>&1; args="$args $name=$A/$arm/step100.pt"; echo "trained $reg $name $(date +%H:%M)"; }
run gradanch100 --lsctr 1 --lscert 0.3 --anch 100
run traceanch3 --lsctr 0 --lscert 0 --lslab 1 --anch 3
$P code/scorer_loss/anch_eval.py $args 2>&1 | grep -v "Warn\|vv = " > $S/anch_$reg.txt; echo "done $reg $(date +%H:%M)"; cat $S/anch_$reg.txt
