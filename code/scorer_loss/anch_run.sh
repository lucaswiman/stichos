#!/bin/bash
# Anchored handwriting gradient (user proposal, 2026-11-19): the gradient through the letter model on Scroll 1, plus, in the same update,
# a charge for getting hand-labelled letters of the three other scrolls wrong. Left half adapted, right half untouched, seed 0.
#   anchonly   : ink loss on the other scrolls' labels alone, nothing from Scroll 1 (control: what does the anchor do by itself)
#   anchletonly: + the letter-reading anchor, still nothing from Scroll 1 (control)
#   grad       : handwriting gradient alone (run earlier: ls_s0_grad_<T>)
#   gradanch   : handwriting gradient + ink anchor
#   gradanchlet: handwriting gradient + ink anchor + letter-reading anchor
#   gradanch10 : handwriting gradient + ink anchor at ten times the weight
# usage: anch_run.sh LETTERSEG_TAG REGION
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; reg=$2
if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi
args="grad=$A/ls_s0_grad_$T/step100.pt"
run() { name=$1; loss=$2; shift 2; arm=${loss}_s0_${name}_$T; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss $loss --seed 0 --lstag $T --tag _${name}_$T "$@" > $A/train_$arm.txt 2>&1; args="$args $name=$A/$arm/step100.pt"; echo "trained $reg $name $(date +%H:%M)"; }
run anchonly spec --anch 1
run gradanch ls --lsctr 1 --lscert 0.3 --anch 1
run gradanchlet ls --lsctr 1 --lscert 0.3 --anch 1 --anchlet 1
run anchletonly spec --anch 1 --anchlet 1
run gradanch10 ls --lsctr 1 --lscert 0.3 --anch 10
$P code/scorer_loss/anch_eval.py $args > $S/anch_$reg.txt 2>&1; echo "done $reg $(date +%H:%M)"; cat $S/anch_$reg.txt
