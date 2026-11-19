#!/bin/bash
# The letter model (LetterSeg) wired into ink training as a gradient (a2_adapt.py --loss ls). Left half adapted, right half untouched, seed 0.
#   grad     : stronger letter centres + definite letters                 (gradient through the frozen letter model only)
#   graddiv  : grad + the mix of letters read must look like Greek        (the diversity preference)
#   online   : ordinary ink loss on the pixels the letter model traces on the current map, refreshed every step
#   all      : grad + diversity + online traces
# usage: ls_run.sh LETTERSEG_TAG r1 r2 ...
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; shift
for reg in "$@"; do
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
  run() { name=$1; shift; arm=ls_s0_${name}_$T; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed 0 --lstag $T --tag _${name}_$T "$@" > $A/train_$arm.txt 2>&1; [ -f $A/$arm/step100.pt ] && args="$args ls_${name}_$T=$A/$arm/step100.pt"; }
  if [ -n "$LS_ARMS2" ]; then   # second batch: diversity of letter shapes (feature similarity), alone and with the online traces; and online traces with a tenth of the learning rate
    run fdiv --lsctr 1 --lscert 0 --lsfdiv 2.0
    run fdivlab --lsctr 0 --lscert 0 --lsfdiv 2.0 --lslab 1
    run fdivonly --lsctr 0 --lscert 0 --lsfdiv 2.0
    $P code/scorer_loss/apply_weights.py $args >> $S/ls_$reg.txt 2>&1; echo "done2 $reg $(date +%H:%M)"; grep "ls_fdiv.*_$T" $S/ls_$reg.txt | cut -c1-120; continue
  fi
  run grad --lsctr 1 --lscert 0.3
  run graddiv --lsctr 1 --lscert 0.3 --lsdiv 1.0
  run online --lsctr 0 --lscert 0 --lslab 1
  run all --lsctr 1 --lscert 0.3 --lsdiv 1.0 --lslab 1
  $P code/scorer_loss/apply_weights.py $args >> $S/ls_$reg.txt 2>&1; echo "done $reg $(date +%H:%M)"; grep "ls_.*_$T" $S/ls_$reg.txt | cut -c1-120
done
